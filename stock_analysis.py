"""
Stock analysis and a statistical forecast for a single ticker.

analyse(close)  -> key statistics and trend/momentum readings
forecast(close) -> probability the price is higher in HORIZON trading days, with its
                   walk-forward (out-of-sample) accuracy, plus a price range from volatility

The forecast is a statistical estimate, not a guarantee. Its accuracy is measured on
data the model was not trained on, and compared against a naive baseline.
"""
import numpy as np
import pandas as pd

HORIZON = 21            # trading days, roughly one month
TRADING_DAYS = 252      # trading days per year
MIN_HISTORY = 300       # rows needed before the 252-day features are available
TEST_FOLDS = 5          # walk-forward test periods
PURGE = HORIZON         # gap between training and test, so labels do not overlap


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(n).mean()
    loss = (-delta.clip(upper=0)).rolling(n).mean()
    return 100 - 100 / (1 + gain / loss)


def _pct_change_over(close: pd.Series, days: int) -> float:
    return float(close.iloc[-1] / close.iloc[-1 - days] - 1) if len(close) > days else float("nan")


def analyse(close: pd.Series) -> dict:
    """Descriptive statistics and current readings for the latest price."""
    ret = close.pct_change().dropna()
    last_year = close.iloc[-TRADING_DAYS:]
    drawdown = close / close.cummax() - 1
    fast, slow = close.rolling(20).mean(), close.rolling(50).mean()
    rsi_now = float(rsi(close).iloc[-1])

    return {
        "last_price": float(close.iloc[-1]),
        "last_date": close.index[-1],
        "change_1d": _pct_change_over(close, 1),
        "change_1m": _pct_change_over(close, 21),
        "change_3m": _pct_change_over(close, 63),
        "change_1y": _pct_change_over(close, TRADING_DAYS),
        "high_52w": float(last_year.max()),
        "low_52w": float(last_year.min()),
        "from_high_52w": float(close.iloc[-1] / last_year.max() - 1),
        "volatility_1y": float(ret.iloc[-TRADING_DAYS:].std() * np.sqrt(TRADING_DAYS)),
        "max_drawdown_all": float(drawdown.min()),
        "current_drawdown": float(drawdown.iloc[-1]),
        "rsi": rsi_now,
        "ma_fast": float(fast.iloc[-1]),
        "ma_slow": float(slow.iloc[-1]),
        "trend": "up" if fast.iloc[-1] > slow.iloc[-1] else "down",
        "pct_up_days_1y": float((ret.iloc[-TRADING_DAYS:] > 0).mean()),
        "years_of_data": (close.index[-1] - close.index[0]).days / 365.25,
    }


def features(close: pd.Series) -> pd.DataFrame:
    ret = close.pct_change()
    f = pd.DataFrame(index=close.index)
    f["ret_1"] = ret
    f["ret_5"] = close.pct_change(5)
    f["ret_21"] = close.pct_change(21)
    f["ma_ratio"] = close.rolling(20).mean() / close.rolling(50).mean() - 1
    f["vol_20"] = ret.rolling(20).std()
    f["rsi"] = rsi(close)
    f["from_high_252"] = close / close.rolling(TRADING_DAYS).max() - 1
    return f


class _Logistic:
    """Standardised logistic regression with L2 penalty, fitted by gradient descent."""

    def __init__(self, steps: int = 800, lr: float = 0.1, l2: float = 1e-3):
        self.steps, self.lr, self.l2 = steps, lr, l2

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_Logistic":
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0) + 1e-12
        Z = (X - self.mu) / self.sd
        self.w = np.zeros(Z.shape[1])
        self.b = 0.0
        for _ in range(self.steps):
            p = 1 / (1 + np.exp(-(Z @ self.w + self.b)))
            err = p - y
            self.w -= self.lr * (Z.T @ err / len(y) + self.l2 * self.w)
            self.b -= self.lr * err.mean()
        return self

    def prob_up(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mu) / self.sd
        return 1 / (1 + np.exp(-(Z @ self.w + self.b)))


BUY_PROB = 0.55         # chance of a rise above which the forecast supports buying
MIN_EDGE = 0.02         # model must beat the naive guess by this much on past data
STOP_SIGMAS = 2.0       # stop-loss placed this many one-month standard deviations below price


def suggest(a: dict, f: dict) -> dict:
    """
    Rule-based suggestion for one stock. It recommends BUY only when all three agree:
    the trend is up, the forecast chance of a rise is high, and the model has shown an
    edge on past data. Otherwise it recommends HOLD. It never recommends SELL on its
    own; that needs an existing position.
    """
    reasons = []
    edge = f["model_accuracy"] - f["baseline_accuracy"]
    trend_up = a["trend"] == "up"
    prob_ok = f["prob_up"] >= BUY_PROB
    edge_ok = not pd.isna(edge) and edge >= MIN_EDGE

    reasons.append("Trend is up (20-day above 50-day average)" if trend_up
                   else "Trend is down (20-day below 50-day average)")
    reasons.append(f"Forecast chance of a rise: {f['prob_up']:.0%} "
                   f"(needs {BUY_PROB:.0%} or more)")
    reasons.append(f"Model vs naive guess on past data: {f['model_accuracy']:.0%} vs "
                   f"{f['baseline_accuracy']:.0%} (needs a {MIN_EDGE * 100:.0f}-point edge)")

    if trend_up and prob_ok and edge_ok:
        signal = "BUY"
    else:
        signal = "HOLD"
        reasons.append("Not all three conditions are met, so no trade is suggested.")

    # The 68% band is +/- one horizon sigma in log terms, so its half-width gives sigma
    horizon_sigma = (np.log(f["bands"]["high_68"]) - np.log(f["bands"]["low_68"])) / 2
    stop = a["last_price"] * float(np.exp(-STOP_SIGMAS * horizon_sigma))

    return {
        "signal": signal,
        "reasons": reasons,
        "stop_loss": float(stop) if signal == "BUY" else None,
        "price": a["last_price"],
    }


def forecast_path(close: pd.Series, horizon: int = HORIZON) -> pd.DataFrame:
    """
    Price bands for each of the next `horizon` trading days, from historical volatility
    with zero drift. Dates are weekdays after the last price (public holidays not removed).
    """
    daily_sigma = float(np.log(close).diff().iloc[-TRADING_DAYS:].std())
    steps = np.arange(1, horizon + 1)
    spread = daily_sigma * np.sqrt(steps)
    p0 = float(close.iloc[-1])
    dates = pd.bdate_range(close.index[-1], periods=horizon + 1)[1:]
    return pd.DataFrame({
        "median": p0 * np.ones(horizon),
        "low_68": p0 * np.exp(-1.0 * spread),
        "high_68": p0 * np.exp(1.0 * spread),
        "low_95": p0 * np.exp(-1.96 * spread),
        "high_95": p0 * np.exp(1.96 * spread),
    }, index=dates)


def outcome_stats(close: pd.Series) -> dict:
    """
    What happened over past HORIZON-day windows: how often the price rose, and how often
    it moved by at least one standard deviation of such windows in either direction.
    The threshold is per instrument, so gold, EURUSD and Bitcoin are judged on their own scale.
    Uses only actual history, no model.
    """
    fwd = (close.shift(-HORIZON) / close - 1).dropna()
    move = float(fwd.std())
    return {
        "samples": int(len(fwd)),
        "p_up": float((fwd > 0).mean()),
        "p_gain": float((fwd >= move).mean()),
        "p_loss": float((fwd <= -move).mean()),
        "median_return": float(fwd.median()),
        "p10_return": float(fwd.quantile(0.10)),
        "p90_return": float(fwd.quantile(0.90)),
        "move": move,
    }


def forecast(close: pd.Series) -> dict:
    """
    Estimate the chance of a higher price in HORIZON trading days.

    Accuracy is measured walk-forward: the model is trained on the past only,
    tested on the next block, and the blocks are then averaged. The baseline
    predicts whatever outcome was most common in the training data.
    """
    if len(close) < MIN_HISTORY:
        raise ValueError(f"Need at least {MIN_HISTORY} trading days of history.")

    X = features(close)
    y = (close.shift(-HORIZON) / close - 1 > 0).astype(float).rename("y")
    data = pd.concat([X, y], axis=1).dropna()
    xs, ys = data.drop(columns="y").values, data["y"].values

    n = len(data)
    first_test = int(n * 0.5)
    block = (n - first_test) // TEST_FOLDS
    model_hits, base_hits, tested = 0, 0, 0
    for k in range(TEST_FOLDS):
        t0 = first_test + k * block
        t1 = t0 + block
        train_end = t0 - PURGE
        if train_end <= 0:
            continue
        clf = _Logistic().fit(xs[:train_end], ys[:train_end])
        majority = 1.0 if ys[:train_end].mean() >= 0.5 else 0.0
        pred = (clf.prob_up(xs[t0:t1]) >= 0.5).astype(float)
        model_hits += (pred == ys[t0:t1]).sum()
        base_hits += (majority == ys[t0:t1]).sum()
        tested += t1 - t0

    final = _Logistic().fit(xs, ys)
    latest = X.iloc[[-1]].values
    prob_up = float(final.prob_up(latest)[0])

    # Price range for the next HORIZON days, from historical volatility, zero drift
    daily_sigma = float(np.log(close).diff().iloc[-TRADING_DAYS:].std())
    horizon_sigma = daily_sigma * np.sqrt(HORIZON)
    p0 = float(close.iloc[-1])
    bands = {
        "low_68": p0 * np.exp(-1.0 * horizon_sigma),
        "high_68": p0 * np.exp(1.0 * horizon_sigma),
        "low_95": p0 * np.exp(-1.96 * horizon_sigma),
        "high_95": p0 * np.exp(1.96 * horizon_sigma),
    }

    return {
        "prob_up": prob_up,
        "model_accuracy": float(model_hits / tested) if tested else float("nan"),
        "baseline_accuracy": float(base_hits / tested) if tested else float("nan"),
        "test_days": int(tested),
        "bands": bands,
        "horizon_days": HORIZON,
    }
