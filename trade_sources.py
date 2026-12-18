"""
Report which component placed each trade on the Exness demo account.

Each order carries a tag (MT5 "magic number") set by the code that placed it:
  phone  = the phone trading page (mobile_trade.py); also the tag on trades made before tagging existed
  bot    = the automated trader (strategy_runner.py)
  other  = placed outside this project (for example in the MT5 terminal by hand); these show magic 0

Trades placed by the phone page and by the old trader before tagging BOTH used the phone tag,
so trades from before the change cannot be told apart. Only trades from now on are sorted reliably.

Run:  python trade_sources.py [days]      (default: last 7 days)
"""
import datetime as dt
import sys

import MetaTrader5 as mt5

import exness_link as x

ENTRY_IN, ENTRY_OUT = 0, 1


def source_of(magic: int) -> str:
    return x.MAGIC_SOURCE.get(magic, "other")


def main() -> None:
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    x.connect()
    now = dt.datetime.now()
    deals = sorted(mt5.history_deals_get(now - dt.timedelta(days=days), now + dt.timedelta(days=1)) or [],
                   key=lambda d: d.time)
    deals = [d for d in deals if d.symbol]          # skip balance and archive entries
    totals: dict[str, dict] = {}
    print(f"{'time':<19} {'source':<7} {'symbol':<10} {'side':<5} {'lots':>5} {'price':>10} {'profit':>9}  comment")
    for d in deals:
        src = source_of(d.magic)
        if d.entry == ENTRY_OUT:
            t = totals.setdefault(src, {"closed": 0, "profit": 0.0})
            t["closed"] += 1
            t["profit"] += d.profit
        side = "BUY" if d.type == mt5.DEAL_TYPE_BUY else "SELL"
        print(f"{dt.datetime.fromtimestamp(d.time):%Y-%m-%d %H:%M:%S} {src:<7} {d.symbol:<10} {side:<5} "
              f"{d.volume:>5g} {d.price:>10.3f} {d.profit:>9.2f}  {d.comment}")
    print("\nClosed trades by source:")
    for src, t in totals.items():
        print(f"  {src:<7} {t['closed']} closed, net profit {t['profit']:+.2f}")
    x.disconnect()


if __name__ == "__main__":
    main()
