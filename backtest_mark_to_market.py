"""
Mark-to-market check for the Donchian breakout (daily bars, full history).

Why this exists: backtest_strategy.max_drawdown() only looks at CLOSED trades, so it misses
losses while a position is open and understates drawdowns. This script values the account
every day, including open positions, and reports the true worst peak-to-trough fall.

Rules are the same as backtest_breakout.py:
  - buy when the close is above the highest high of the previous 20 bars
  - sell at the 2% stop, or when the close is below the lowest low of the previous 10 bars
  - costs of COST_PER_SIDE on each side
Set POSITION_FRACTION to 1.0 for full capital, or 0.10 for the runner's 10% sizing.

Run:  python backtest_mark_to_market.py
"""
import numpy as np
import pandas as pd

import backtest_strategy as base

SYMBOLS = base.SYMBOLS
ENTRY_BARS, EXIT_BARS = 20, 10
STOP_PCT = 0.02
COST_PER_SIDE = base.COST_PER_SIDE
POSITION_FRACTION = 1.0


def donchian_equity(df: pd.DataFrame, fraction: float = POSITION_FRACTION) -> tuple[np.ndarray, int]:
    """Daily account value (1.0 at the start) and the number of trades."""
    c = df["Close"].to_numpy(float)
    h = df["High"].to_numpy(float)
    lo = df["Low"].to_numpy(float)
    n = len(c)
    hh = pd.Series(h).shift(1).rolling(ENTRY_BARS).max().to_numpy()
    ll = pd.Series(lo).shift(1).rolling(EXIT_BARS).min().to_numpy()

    value = np.ones(n)
    equity = 1.0      # account value while flat
    in_pos, entry_price, trades = False, None, 0
    for i in range(ENTRY_BARS + 1, n):
        if in_pos:
            if lo[i] <= entry_price * (1 - STOP_PCT):
                exit_price, exiting = entry_price * (1 - STOP_PCT), True
            elif c[i] < ll[i]:
                exit_price, exiting = c[i], True
            else:
                exit_price, exiting = None, False
            if exiting:
                equity = equity * (1 - fraction) + equity * fraction * (1 - COST_PER_SIDE) * (exit_price / entry_price) * (1 - COST_PER_SIDE)
                in_pos = False
                value[i] = equity
            else:
                value[i] = equity * (1 - fraction) + equity * fraction * (1 - COST_PER_SIDE) * (c[i] / entry_price)
        elif c[i] > hh[i]:
            in_pos, entry_price, trades = True, c[i], trades + 1
            value[i] = equity * (1 - fraction) + equity * fraction * (1 - COST_PER_SIDE)
        else:
            value[i] = equity
    if in_pos:  # mark the open position at the last close
        value[-1] = equity * (1 - fraction) + equity * fraction * (1 - COST_PER_SIDE) * (c[-1] / entry_price)
    return value, trades


def max_drawdown_from_series(value: np.ndarray) -> float:
    peak = np.maximum.accumulate(value)
    return float((value / peak - 1).min())


def main() -> None:
    base.INTERVAL, base.PERIOD = "1d", "max"
    rows = []
    for sym in SYMBOLS:
        df = base.load(sym)
        if df is None or len(df) < ENTRY_BARS + 10:
            print(f"{sym}: no data")
            continue
        years = (df.index[-1] - df.index[0]).days / 365.25
        value, trades = donchian_equity(df)
        strat_growth = value[-1]
        bh = df["Close"].to_numpy(float)
        bh_value = bh / bh[0]
        rows.append({
            "symbol": sym,
            "years": round(years, 1),
            "trades": trades,
            "strategy CAGR %": 100 * (strat_growth ** (1 / years) - 1),
            "strategy max DD %": 100 * max_drawdown_from_series(value[ENTRY_BARS + 1:]),
            "buy&hold CAGR %": 100 * (bh_value[-1] ** (1 / years) - 1),
            "buy&hold max DD %": 100 * max_drawdown_from_series(bh_value),
        })
    report = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(f"Position fraction: {POSITION_FRACTION:.0%} of account per trade, daily mark-to-market")
    print(report.to_string(index=False, float_format=lambda v: f"{v:,.1f}"))
    if rows:
        print(f"\nAverage CAGR: strategy {report['strategy CAGR %'].mean():.1f}%   "
              f"buy & hold {report['buy&hold CAGR %'].mean():.1f}%")
        print(f"Worst drawdown: strategy {report['strategy max DD %'].min():.1f}%   "
              f"buy & hold {report['buy&hold max DD %'].min():.1f}%")


if __name__ == "__main__":
    main()
