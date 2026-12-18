"""
Exness MT5 link: DEMO ACCOUNTS ONLY.

Requires the MetaTrader 5 terminal to be installed, running and logged in to an Exness
demo account, with "Allow algorithmic trading" turned on (Tools -> Options -> Expert Advisors).

Scope is deliberately narrow:
  - refuses to run on a live account
  - buys only; no automatic selling
  - whole shares, converted to MT5 lots
  - one market order per call, with an optional stop-loss
"""
import math
from dataclasses import dataclass

import MetaTrader5 as mt5

TERMINAL_PATH = r"C:\Program Files\MetaTrader 5\terminal64.exe"
# Every order is tagged with the source that placed it, using MT5's "magic number".
# "phone" = the phone trading page (mobile_trade.py); "bot" = strategy_runner.py.
# Orders placed outside this project use magic 0 and show as "other" in trade_sources.py.
MAGIC = 20261215           # phone page; kept as before so older trades keep their tag
BOT_MAGIC = 20261216       # strategy_runner.py
DASHBOARD_MAGIC = 20261217 # trade section of the analysis dashboard (app.py)
SOURCE_MAGIC = {"phone": MAGIC, "bot": BOT_MAGIC, "dashboard": DASHBOARD_MAGIC}
MAGIC_SOURCE = {v: k for k, v in SOURCE_MAGIC.items()}
DEVIATION_POINTS = 20      # max price slippage accepted on a market order
MAX_POSITION_SHARE = 0.10  # one stock may use at most this share of the demo balance


class ExnessError(RuntimeError):
    pass


@dataclass
class OrderResult:
    ok: bool
    message: str
    ticket: int | None = None
    price: float | None = None


def connect() -> dict:
    """Attach to the running terminal. Raises ExnessError if it is not reachable or not a demo."""
    if not mt5.initialize(path=TERMINAL_PATH, timeout=60000):
        code, msg = mt5.last_error()
        raise ExnessError(f"Cannot reach the MT5 terminal ({code}: {msg}). "
                          "Is it open and logged in?")
    acc = mt5.account_info()
    if acc is None:
        raise ExnessError("No account is logged in to the terminal.")
    if acc.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
        mt5.shutdown()
        raise ExnessError("The logged-in account is NOT a demo account. This app only trades demo accounts.")
    info = mt5.terminal_info()
    return {
        "login": acc.login,
        "server": acc.server,
        "balance": acc.balance,
        "currency": acc.currency,
        "algo_trading": bool(info.trade_allowed),
    }


def disconnect() -> None:
    mt5.shutdown()


def exness_symbol(ticker: str) -> str | None:
    """Map a plain US ticker (AAPL) to the Exness symbol (AAPLm), if Exness lists it."""
    for candidate in (f"{ticker}m", ticker):
        if mt5.symbol_info(candidate) is not None:
            mt5.symbol_select(candidate, True)
            return candidate
    return None


def quote(symbol: str) -> tuple[float, float]:
    tick = mt5.symbol_info_tick(symbol)
    if tick is None or tick.ask <= 0:
        raise ExnessError(f"No live quote for {symbol}. The market may be closed.")
    return tick.bid, tick.ask


def shares_to_lots(symbol: str, shares: int) -> float:
    """Convert whole shares to MT5 lots, rounded down to the symbol's lot step."""
    info = mt5.symbol_info(symbol)
    lots = shares / info.trade_contract_size
    step = info.volume_step
    return math.floor(lots / step) * step


def account_summary() -> dict:
    acc = mt5.account_info()
    return {"balance": acc.balance, "equity": acc.equity, "margin_free": acc.margin_free,
            "currency": acc.currency, "login": acc.login, "server": acc.server}


def open_positions() -> list[dict]:
    rows = []
    for p in mt5.positions_get() or []:
        tick = mt5.symbol_info_tick(p.symbol)
        rows.append({
            "ticket": p.ticket, "symbol": p.symbol, "volume": p.volume,
            "side": "BUY" if p.type == mt5.POSITION_TYPE_BUY else "SELL",
            "open": p.price_open, "sl": p.sl, "tp": p.tp, "profit": p.profit,
            "price": tick.bid if p.type == mt5.POSITION_TYPE_BUY else tick.ask,
        })
    return rows


def close_position(ticket: int, source: str = "phone") -> OrderResult:
    """Close a whole position at market. Demo accounts only (checked by connect())."""
    matches = [p for p in (mt5.positions_get() or []) if p.ticket == ticket]
    if not matches:
        return OrderResult(False, f"Position {ticket} is no longer open.")
    p = matches[0]
    tick = mt5.symbol_info_tick(p.symbol)
    is_buy = p.type == mt5.POSITION_TYPE_BUY
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": p.symbol,
        "volume": p.volume,
        "type": mt5.ORDER_TYPE_SELL if is_buy else mt5.ORDER_TYPE_BUY,
        "position": p.ticket,
        "price": tick.bid if is_buy else tick.ask,
        "deviation": DEVIATION_POINTS,
        "magic": SOURCE_MAGIC[source],
        "comment": f"{source} close",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    res = mt5.order_send(request)
    if res is None:
        code, msg = mt5.last_error()
        return OrderResult(False, f"Close not sent ({code}: {msg}).")
    if res.retcode != mt5.TRADE_RETCODE_DONE:
        return OrderResult(False, f"Broker rejected the close: {res.retcode} {res.comment}")
    return OrderResult(True, f"Closed {p.volume:g} lot(s) of {p.symbol} at {res.price}",
                       ticket=ticket, price=res.price)


def modify_stop(ticket: int, sl: float) -> OrderResult:
    """Move the stop-loss of an open position. Broker validates the level."""
    matches = [p for p in (mt5.positions_get() or []) if p.ticket == ticket]
    if not matches:
        return OrderResult(False, f"Position {ticket} is no longer open.")
    p = matches[0]
    res = mt5.order_send({"action": mt5.TRADE_ACTION_SLTP, "position": ticket,
                          "symbol": p.symbol, "sl": float(sl), "tp": p.tp})
    if res is None:
        code, msg = mt5.last_error()
        return OrderResult(False, f"Change not sent ({code}: {msg}).")
    if res.retcode != mt5.TRADE_RETCODE_DONE:
        return OrderResult(False, f"Broker rejected the stop-loss: {res.retcode} {res.comment}")
    return OrderResult(True, f"Stop-loss set to {sl:g}", ticket=ticket)


RULES_FILE = "trade_rules.json"   # ticket -> {"symbol", "target_pct", "trail_pct"}; read by trade_manager.py


def _load_rules() -> dict:
    import json
    import os
    if not os.path.exists(RULES_FILE):
        return {}
    with open(RULES_FILE, encoding="utf-8") as f:
        return json.load(f)


def _save_rule(ticket: int, rule: dict) -> None:
    import json
    rules = _load_rules()
    rules[str(ticket)] = rule
    with open(RULES_FILE, "w", encoding="utf-8") as f:
        json.dump(rules, f, indent=2)


def place_buy_volume(symbol: str, lots: float, target_pct: float, trail_pct: float,
                     source: str = "phone") -> OrderResult:
    """Market BUY by lots. Target above entry, trailing stop below price. Demo accounts only."""
    return _place_market(symbol, lots, target_pct, trail_pct, "BUY", source)


def place_sell_volume(symbol: str, lots: float, target_pct: float, trail_pct: float,
                      source: str = "phone") -> OrderResult:
    """
    Market SELL (short) by lots. Target below entry, trailing stop above price.
    Demo accounts only.
    """
    return _place_market(symbol, lots, target_pct, trail_pct, "SELL", source)


def _place_market(symbol: str, lots: float, target_pct: float, trail_pct: float, side: str,
                  source: str = "phone") -> OrderResult:
    """
    Every order must carry:
      target_pct: take-profit, as a percentage from the entry price, in the profit direction (set on the broker)
      trail_pct:  trailing stop-loss, as a percentage from the price, on the loss side (kept moving by trade_manager.py)
    """
    if not (0 < target_pct <= 100):
        return OrderResult(False, "Target profit % must be between 0 and 100.")
    if not (0 < trail_pct < 100):
        return OrderResult(False, "Trailing stop % must be between 0 and 100.")
    info = mt5.symbol_info(symbol)
    if info is None:
        return OrderResult(False, f"{symbol} is not listed on this account.")
    mt5.symbol_select(symbol, True)
    if info.trade_mode != mt5.SYMBOL_TRADE_MODE_FULL:
        return OrderResult(False, f"Trading is not allowed on {symbol} right now.")
    if lots < info.volume_min or lots > info.volume_max:
        return OrderResult(False, f"Volume must be between {info.volume_min:g} and {info.volume_max:g} lots.")
    steps = round(lots / info.volume_step)
    if abs(steps * info.volume_step - lots) > 1e-9:
        return OrderResult(False, f"Volume must be a multiple of {info.volume_step:g} lots.")
    bid, ask = quote(symbol)
    if side == "BUY":
        price = ask
        stop = round(ask * (1 - trail_pct / 100), info.digits)
        target = round(ask * (1 + target_pct / 100), info.digits)
        order_type = mt5.ORDER_TYPE_BUY
    else:
        price = bid
        stop = round(bid * (1 + trail_pct / 100), info.digits)
        target = round(bid * (1 - target_pct / 100), info.digits)
        order_type = mt5.ORDER_TYPE_SELL
    if target <= 0:
        return OrderResult(False, "Target would be below zero. Lower the target %.")
    request = {
        "action": mt5.TRADE_ACTION_DEAL, "symbol": symbol, "volume": float(lots),
        "type": order_type, "price": price, "deviation": DEVIATION_POINTS,
        "magic": SOURCE_MAGIC[source], "comment": f"{source} {side.lower()}",
        "type_time": mt5.ORDER_TIME_GTC, "type_filling": mt5.ORDER_FILLING_IOC,
        "sl": float(stop), "tp": float(target),
    }
    res = mt5.order_send(request)
    if res is None:
        code, msg = mt5.last_error()
        return OrderResult(False, f"Order not sent ({code}: {msg}).")
    if res.retcode != mt5.TRADE_RETCODE_DONE:
        return OrderResult(False, f"Broker rejected the order: {res.retcode} {res.comment}")
    _save_rule(res.order, {"symbol": symbol, "side": side, "target_pct": target_pct, "trail_pct": trail_pct,
                           "source": source})
    direction = "above" if side == "BUY" else "below"
    return OrderResult(True,
                       f"{side} filled: {lots:g} lot(s) of {symbol} at {res.price}. "
                       f"Target {target} (+{target_pct:g}%), trailing stop {trail_pct:g}% {direction} price.",
                       ticket=res.order, price=res.price)
