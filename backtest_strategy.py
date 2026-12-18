"""
Backtest of the strategy_runner.py rules on hourly history (last ~730 days from Yahoo Finance).

Rules simulated (same as strategy_runner.py):
  - enter long at the close of the bar where fast SMA crosses above slow SMA
  - exit at the stop (2% below entry), the target (20% above entry), or the close of the bar
    where fast SMA crosses below slow SMA, whichever comes first
  - one position per symbol at a time
  - each trade uses POSITION_FRACTION of the symbol's allocation (the runner's 10% notional cap)

Simplifications (they change the numbers, so read them):
  - the trailing stop is NOT modelled: only the fixed 2% initial stop
  - stop and target are checked on bar high/low; if both hit in one bar, the stop is assumed first
  - costs: COST_PER_SIDE on each entry and exit (spread + commission, assumed)
  - Yahoo hourly data has gaps, and yfinance intraday history is limited to ~730 days

Run:  python backtest_strategy.py
"""
import numpy as np
import pandas as pd
import yfinance as yf

import instruments

SYMBOLS = ["EURUSD", "GBPUSD", "USDJPY", "XAUUSD", "AAPL", "MSFT"]
INTERVAL = "1h"
PERIOD = "730d"
FAST, SLOW = 20, 50
STOP_PCT, TARGET_PCT = 0.02, 0.20
COST_PER_SIDE = 0.0005        # 0.05% assumed per side
POSITION_FRACTION = 0.10      # share of the symbol's allocation per trade


def load(symbol: str) -> pd.DataFrame | None:
    ticker = instruments.resolve(symbol)
    data = yf.download(ticker, period=PERIOD, interval=INTERVAL, auto_adjust=True, progress=False)
    if data is None or data.empty:
        return None
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    return data[["High", "Low", "Close"]].dropna()


def simulate(df: pd.DataFrame) -> list[dict]:
    c = df["Close"].to_numpy(dtype=float)
    h = df["High"].to_numpy(dtype=float)
    lo = df["Low"].to_numpy(dtype=float)
    fast = pd.Series(c).rolling(FAST).mean().to_numpy()
    slow = pd.Series(c).rolling(SLOW).mean().to_numpy()
    n = len(c)

    trades, entry, entry_i = [], None, None
    for i in range(SLOW, n):
        up = fast[i - 1] <= slow[i - 1] and fast[i] > slow[i]
        down = fast[i - 1] >= slow[i - 1] and fast[i] < slow[i]
        if entry is not None:
            if lo[i] <= entry * (1 - STOP_PCT):
                exit_price, reason = entry * (1 - STOP_PCT), "stop"
            elif h[i] >= entry * (1 + TARGET_PCT):
                exit_price, reason = entry * (1 + TARGET_PCT), "target"
            elif down:
                exit_price, reason = c[i], "cross"
            else:
                continue
            ret = exit_price / entry - 1 - 2 * COST_PER_SIDE
            trades.append({"exit_time": df.index[i], "ret": ret, "reason": reason, "bars": i - entry_i,
                           "entry_i": entry_i, "exit_i": i})
            entry = None
        elif up:
            entry, entry_i = c[i], i
    if entry is not None:  # close anything still open at the end of the data
        ret = c[-1] / entry - 1 - 2 * COST_PER_SIDE
        trades.append({"exit_time": df.index[-1], "ret": ret, "reason": "end of data", "bars": n - 1 - entry_i,
                       "entry_i": entry_i, "exit_i": n - 1})
    return trades


def growth(trades: list[dict]) -> float:
    g = 1.0
    for t in trades:
        g *= 1 + POSITION_FRACTION * t["ret"]
    return g


def max_drawdown(df: pd.DataFrame, trades: list[dict]) -> float:
    """
    Worst peak-to-trough fall of the account, valued on EVERY bar, including open positions.
    (Closed-trade-only drawdown understates losses that happen while a trade is open.)
    """
    c = df["Close"].to_numpy(dtype=float)
    value = np.ones(len(c))
    eq, prev = 1.0, 0
    for t in trades:
        e, x = t["entry_i"], t["exit_i"]
        value[prev:e] = eq                                   # flat before entry
        for i in range(e, x):                                # open: mark to market
            value[i] = eq * (1 + POSITION_FRACTION * (c[i] / c[e] - 1 - COST_PER_SIDE))
        value[x] = eq * (1 + POSITION_FRACTION * t["ret"])   # closed at the trade's return
        eq, prev = value[x], x + 1
    value[prev:] = eq                                        # flat after the last trade
    peak = np.maximum.accumulate(value)
    return float((value / peak - 1).min())


def main() -> None:
    rows, all_trades = [], {}
    for sym in SYMBOLS:
        df = load(sym)
        if df is None or len(df) < SLOW + 10:
            print(f"{sym}: no data")
            continue
        trades = simulate(df)
        all_trades[sym] = trades
        bh = df["Close"].iloc[-1] / df["Close"].iloc[0] - 1
        wins = [t for t in trades if t["ret"] > 0]
        halves = np.array_split(np.arange(len(trades)), 2) if len(trades) >= 2 else []
        first = growth([trades[i] for i in halves[0]]) if len(halves) else float("nan")
        second = growth([trades[i] for i in halves[1]]) if len(halves) else float("nan")
        rows.append({
            "symbol": sym,
            "period": f"{df.index[0].date()} to {df.index[-1].date()}",
            "trades": len(trades),
            "win %": 100 * len(wins) / len(trades) if trades else 0,
            "avg trade %": 100 * np.mean([t["ret"] for t in trades]) if trades else 0,
            "strategy growth": growth(trades),
            "max DD": max_drawdown(df, trades),
            "1st half": first,
            "2nd half": second,
            "buy&hold %": 100 * bh,
        })

    report = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(report.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))

    if rows:
        print(f"\nPortfolio (equal allocation, average of symbol growth): "
              f"{np.mean(report['strategy growth']):.3f}x   "
              f"worst symbol drawdown: {report['max DD'].min():.1%}")
        reasons = pd.Series([t["reason"] for ts in all_trades.values() for t in ts]).value_counts()
        print("Exit reasons:", dict(reasons))
        print(f"Assumptions: cost {COST_PER_SIDE:.2%} per side, position {POSITION_FRACTION:.0%} of allocation, "
              f"trailing stop not modelled.")


if __name__ == "__main__":
    main()
