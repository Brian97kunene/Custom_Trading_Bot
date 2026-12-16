"""
Trailing-stop tracker for trades placed through mobile_trade.py.

Every order placed by the app has a rule saved in trade_rules.json (target % and trailing %).
This process keeps each of those trades' stop-loss trailing: the stop moves up with the price
and never moves down. The take-profit target is set on the broker, so it works even if this
process is not running; the trailing stop needs this process to keep running.

Run (in the project folder, with MT5 open and logged in to the Exness demo):
    python trade_manager.py

Demo accounts only: exness_link.connect() refuses any other account.
Trades without a rule (placed outside the app) are ignored.
"""
import datetime as dt
import time

import MetaTrader5 as mt5

import exness_link as x

CHECK_SECONDS = 5


def trail_once() -> None:
    rules = x._load_rules()
    for p in mt5.positions_get() or []:
        rule = rules.get(str(p.ticket))
        if rule is None:
            continue
        tick = mt5.symbol_info_tick(p.symbol)
        si = mt5.symbol_info(p.symbol)
        eps = 10 ** -si.digits
        if p.type == mt5.POSITION_TYPE_BUY:
            # Long: stop sits below the bid and only moves up
            new_sl = round(tick.bid * (1 - rule["trail_pct"] / 100), si.digits)
            move = p.sl == 0 or new_sl > p.sl + eps
        elif p.type == mt5.POSITION_TYPE_SELL:
            # Short: stop sits above the ask and only moves down
            new_sl = round(tick.ask * (1 + rule["trail_pct"] / 100), si.digits)
            move = p.sl == 0 or new_sl < p.sl - eps
        else:
            continue
        if move:
            res = x.modify_stop(p.ticket, new_sl)
            stamp = dt.datetime.now().strftime("%H:%M:%S")
            print(f"{stamp} {p.symbol} #{p.ticket}: stop {p.sl} -> {new_sl} | {res.message}",
                  flush=True)


def main() -> None:
    x.connect()
    print("trade manager running (demo account). Ctrl+C to stop.", flush=True)
    try:
        while True:
            trail_once()
            time.sleep(CHECK_SECONDS)
    except KeyboardInterrupt:
        print("stopped", flush=True)
    finally:
        x.disconnect()


if __name__ == "__main__":
    main()
