"""
Donchian channel breakout backtest (trend following), same data, costs, sizing and stop as backtest_strategy.py.

Rules:
  - enter long at the close when the close is above the highest high of the previous ENTRY_BARS bars
  - exit at the 2% stop, or at the close when the close is below the lowest low of the previous EXIT_BARS bars
  - no profit target (trend following lets winners run)

The lengths (20 entry, 10 exit) are the classic Donchian values, chosen in advance and NOT tuned.
Run:  python backtest_breakout.py
"""
import numpy as np
import pandas as pd

import backtest_strategy as base

SYMBOLS = base.SYMBOLS
ENTRY_BARS, EXIT_BARS = 20, 10
STOP_PCT, COST_PER_SIDE = base.STOP_PCT, base.COST_PER_SIDE


def simulate(df: pd.DataFrame) -> list[dict]:
    c = df["Close"].to_numpy(dtype=float)
    h = df["High"].to_numpy(dtype=float)
    lo = df["Low"].to_numpy(dtype=float)
    # Channel levels use only bars BEFORE the current one (no look-ahead)
    hh = pd.Series(h).shift(1).rolling(ENTRY_BARS).max().to_numpy()
    ll = pd.Series(lo).shift(1).rolling(EXIT_BARS).min().to_numpy()
    n = len(c)

    trades, entry, entry_i = [], None, None
    for i in range(ENTRY_BARS + 1, n):
        if entry is not None:
            if lo[i] <= entry * (1 - STOP_PCT):
                exit_price, reason = entry * (1 - STOP_PCT), "stop"
            elif c[i] < ll[i]:
                exit_price, reason = c[i], "channel exit"
            else:
                continue
            ret = exit_price / entry - 1 - 2 * COST_PER_SIDE
            trades.append({"exit_time": df.index[i], "ret": ret, "reason": reason, "bars": i - entry_i,
                           "entry_i": entry_i, "exit_i": i})
            entry = None
        elif c[i] > hh[i]:
            entry, entry_i = c[i], i
    if entry is not None:
        ret = c[-1] / entry - 1 - 2 * COST_PER_SIDE
        trades.append({"exit_time": df.index[-1], "ret": ret, "reason": "end of data", "bars": n - 1 - entry_i,
                       "entry_i": entry_i, "exit_i": n - 1})
    return trades


def main() -> None:
    rows, all_reasons = [], []
    for sym in SYMBOLS:
        df = base.load(sym)
        if df is None or len(df) < ENTRY_BARS + 10:
            print(f"{sym}: no data")
            continue
        trades = simulate(df)
        all_reasons += [t["reason"] for t in trades]
        halves = np.array_split(np.arange(len(trades)), 2) if len(trades) >= 2 else []
        rows.append({
            "symbol": sym,
            "trades": len(trades),
            "win %": 100 * np.mean([t["ret"] > 0 for t in trades]) if trades else 0,
            "avg trade %": 100 * np.mean([t["ret"] for t in trades]) if trades else 0,
            "strategy growth": base.growth(trades),
            "max DD": base.max_drawdown(df, trades),
            "1st half": base.growth([trades[i] for i in halves[0]]) if len(halves) else float("nan"),
            "2nd half": base.growth([trades[i] for i in halves[1]]) if len(halves) else float("nan"),
            "buy&hold %": 100 * (df["Close"].iloc[-1] / df["Close"].iloc[0] - 1),
        })
    report = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(report.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    if rows:
        print(f"\nPortfolio (equal allocation, average growth): {report['strategy growth'].mean():.3f}x   "
              f"worst drawdown: {report['max DD'].min():.1%}")
        print("Exit reasons:", dict(pd.Series(all_reasons).value_counts()))


if __name__ == "__main__":
    main()
