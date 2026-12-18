"""
Automated SMA-crossover trader for the Exness DEMO account.

DRY RUN IS THE DEFAULT: it logs what it would do and places no orders.
To place demo orders:   python strategy_runner.py --live

Each cycle, for every symbol in SYMBOLS, it looks at the last CLOSED bar only:
  - fast SMA crosses above slow SMA  -> BUY  (if all the guards below allow it)
  - fast SMA crosses below slow SMA  -> close the position this runner opened
Each bar is evaluated once.

Guards (checked before every new entry; exits are always allowed):
  - kill switch: create a file named STOP_TRADING in this folder to stop new entries
  - daily loss limit: no new entries once equity is DAILY_LOSS_PCT below the day's start
  - MAX_OPEN positions across all symbols
  - position size: risk RISK_PCT of equity per trade, capped at MAX_POSITION_SHARE of balance
  - every entry carries a broker stop-loss (STOP_PCT) and take-profit (TARGET_PCT);
    trade_manager.py keeps the trailing stop moving while it is running

Files written (all git-ignored):
  strategy_state.json  positions this runner opened, last bar evaluated per symbol
  decisions.jsonl      one line per evaluation: signal, action, reason

Run from this folder with MetaTrader 5 open and logged in to the Exness demo.
"""
import datetime as dt
import json
import os
import sys
import time

import MetaTrader5 as mt5

import exness_link as x
import strategy_logic as logic

# ---- Settings ----
SYMBOLS = ["EURUSD", "GBPUSD", "USDJPY", "XAUUSD", "AAPL", "MSFT"]
TIMEFRAME = mt5.TIMEFRAME_M5   # 5-minute bars (was hourly)
FAST, SLOW = 20, 50            # same windows as sma_crossover_backtest.py
RISK_PCT = 1.0                 # risk 1% of equity per trade
STOP_PCT = 2.0                 # stop-loss 2% from entry (also the trailing distance)
TARGET_PCT = 20.0              # broker take-profit 20% from entry
MAX_OPEN = 5                   # max open positions from this runner
DAILY_LOSS_PCT = 3.0           # stop new entries after a 3% equity drop in a day
CHECK_SECONDS = 300            # check every 5 minutes (was every minute)

KILL_FILE = "STOP_TRADING"
STATE_FILE = "strategy_state.json"
LOG_FILE = "decisions.jsonl"


def _now() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _log(state_log: list, record: dict) -> None:
    record = {"time": _now(), **record}
    state_log.append(record)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    print(f"{record['time']} {record.get('symbol', '-'):>8} {record['action']:<12} {record.get('reason', '')}",
          flush=True)


def _load_state() -> dict:
    if not os.path.exists(STATE_FILE):
        return {"positions": {}, "last_bar": {}, "day": None, "day_start_equity": 0.0}
    with open(STATE_FILE, encoding="utf-8") as f:
        return json.load(f)


def _save_state(state: dict) -> None:
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def _find_position_ticket(symbol: str) -> int | None:
    """The runner's own position on this symbol (matched by magic number), if one is open."""
    for p in mt5.positions_get(symbol=symbol) or []:
        if p.magic == x.BOT_MAGIC:
            return p.ticket
    return None


def _sync_positions(state: dict, log: list) -> None:
    """Forget positions that the broker has already closed (take-profit, stop-loss, or manually)."""
    open_tickets = {p["ticket"] for p in x.open_positions()}
    for symbol, ticket in list(state["positions"].items()):
        if ticket not in open_tickets:
            del state["positions"][symbol]
            _log(log, {"symbol": symbol, "action": "closed", "reason": f"position {ticket} no longer open"})


def _process_symbol(symbol: str, state: dict, live: bool, equity_ok: bool, log: list) -> None:
    broker_symbol = x.exness_symbol(symbol)
    if broker_symbol is None:
        _log(log, {"symbol": symbol, "action": "skip", "reason": "not listed on this account"})
        return

    rates = mt5.copy_rates_from_pos(broker_symbol, TIMEFRAME, 0, SLOW + 10)
    if rates is None or len(rates) < SLOW + 2:
        _log(log, {"symbol": symbol, "action": "skip", "reason": "not enough price history"})
        return

    # rates[-1] is the bar still forming; use only closed bars
    bar_time = int(rates[-2]["time"])
    if state["last_bar"].get(symbol) == bar_time:
        return
    state["last_bar"][symbol] = bar_time

    closes = [float(r["close"]) for r in rates[:-1]]
    signal = logic.crossover_signal(closes, FAST, SLOW)
    price = closes[-1]
    holding = state["positions"].get(symbol)

    if signal == "SELL" and holding is not None:
        if live:
            res = x.close_position(holding, source="bot")
            if res.ok:
                del state["positions"][symbol]
            _log(log, {"symbol": symbol, "action": "close", "reason": res.message, "price": price})
        else:
            _log(log, {"symbol": symbol, "action": "dry:close", "reason": "SMA crossed down", "price": price})
        return

    if signal != "BUY":
        return

    # ---- Entry guards ----
    if holding is not None:
        _log(log, {"symbol": symbol, "action": "skip", "reason": "already holding a position"})
        return
    if os.path.exists(KILL_FILE):
        _log(log, {"symbol": symbol, "action": "skip", "reason": f"{KILL_FILE} file present"})
        return
    if not equity_ok:
        _log(log, {"symbol": symbol, "action": "skip", "reason": "daily loss limit reached"})
        return
    if len(state["positions"]) >= MAX_OPEN:
        _log(log, {"symbol": symbol, "action": "skip", "reason": f"{MAX_OPEN} positions already open"})
        return

    info = mt5.symbol_info(broker_symbol)
    acc = mt5.account_info()
    # Margin the broker needs for one lot, which reflects the account's leverage.
    # If the broker won't say, the position cap falls back to the stricter full-value cap.
    margin_per_lot = mt5.order_calc_margin(mt5.ORDER_TYPE_BUY, broker_symbol, 1.0, price)
    lots = logic.position_lots(
        equity=acc.equity, balance=acc.balance, price=price, stop_pct=STOP_PCT, risk_pct=RISK_PCT,
        contract_size=info.trade_contract_size, volume_min=info.volume_min,
        volume_step=info.volume_step, volume_max=info.volume_max,
        max_share=x.MAX_POSITION_SHARE, margin_per_lot=margin_per_lot,
    )
    if lots == 0:
        _log(log, {"symbol": symbol, "action": "skip", "reason": "position too small for the broker minimum"})
        return

    if not live:
        _log(log, {"symbol": symbol, "action": "dry:buy", "price": price, "lots": lots,
                   "reason": "SMA crossed up"})
        return

    res = x.place_buy_volume(broker_symbol, lots, TARGET_PCT, STOP_PCT, source="bot")
    if res.ok:
        ticket = _find_position_ticket(broker_symbol)
        state["positions"][symbol] = ticket if ticket is not None else res.ticket
    _log(log, {"symbol": symbol, "action": "buy" if res.ok else "rejected", "lots": lots,
               "price": price, "reason": res.message})


def main() -> None:
    live = "--live" in sys.argv
    mode = "LIVE DEMO ORDERS" if live else "DRY RUN (no orders)"
    info = x.connect()
    print(f"Connected to demo account {info['login']} ({info['server']}), balance {info['balance']:.2f}. "
          f"Mode: {mode}. Ctrl+C to stop.", flush=True)

    state = _load_state()
    log: list = []
    try:
        while True:
            today = dt.date.today().isoformat()
            summary = x.account_summary()
            if state["day"] != today:
                state["day"] = today
                state["day_start_equity"] = summary["equity"]

            equity_ok = not logic.daily_limit_hit(state["day_start_equity"], summary["equity"], DAILY_LOSS_PCT)
            _sync_positions(state, log)
            for symbol in SYMBOLS:
                try:
                    _process_symbol(symbol, state, live, equity_ok, log)
                except Exception as e:  # one bad symbol must not stop the others
                    _log(log, {"symbol": symbol, "action": "error", "reason": str(e)})
            _save_state(state)
            time.sleep(CHECK_SECONDS)
    except KeyboardInterrupt:
        print("stopped", flush=True)
    finally:
        _save_state(state)
        x.disconnect()


if __name__ == "__main__":
    main()
