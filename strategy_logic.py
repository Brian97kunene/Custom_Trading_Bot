"""
Pure strategy logic: no broker calls, so it can be tested without MetaTrader.

Signal:  SMA crossover on closed bars (same idea as sma_crossover_backtest.py).
         BUY  on the bar where the fast average crosses above the slow average.
         SELL on the bar where it crosses below.
Sizing:  risk a fixed % of equity per trade; the stop distance sets the position size.
"""
import math


def sma(values: list[float], n: int) -> float:
    """Simple moving average of the last n values."""
    if n <= 0 or len(values) < n:
        raise ValueError("not enough values for the average")
    return sum(values[-n:]) / n


def crossover_signal(closes: list[float], fast: int, slow: int) -> str | None:
    """
    closes: closed-bar closes, oldest first, with the most recent closed bar last.
    Returns "BUY", "SELL", or None when no crossover happened on the last bar.
    """
    if len(closes) < slow + 1:
        return None
    now_fast, now_slow = sma(closes, fast), sma(closes, slow)
    prev = closes[:-1]
    prev_fast, prev_slow = sma(prev, fast), sma(prev, slow)
    if prev_fast <= prev_slow and now_fast > now_slow:
        return "BUY"
    if prev_fast >= prev_slow and now_fast < now_slow:
        return "SELL"
    return None


def position_lots(equity: float, balance: float, price: float, stop_pct: float,
                  risk_pct: float, contract_size: float, volume_min: float,
                  volume_step: float, volume_max: float, max_share: float,
                  margin_per_lot: float | None = None) -> float:
    """
    Lots to buy so that a stop-loss `stop_pct` below entry loses about `risk_pct` of equity.
    Also capped so that the cost of the position is at most `max_share` of the balance:
      - if margin_per_lot is given (the broker's margin for one lot, which depends on leverage),
        the cap is on the margin the position ties up
      - otherwise the cap is on the full notional value of the position
    Returns 0 when the trade is too small to meet the broker's minimum.

    Assumes the account currency is the same as the quote currency (true for USD accounts
    on USD-quoted symbols). For other pairs the size is approximate.
    """
    if price <= 0 or stop_pct <= 0 or contract_size <= 0 or volume_step <= 0:
        return 0.0
    risk_amount = equity * risk_pct / 100
    stop_distance = price * stop_pct / 100
    lots_for_risk = risk_amount / stop_distance / contract_size
    if margin_per_lot is not None and margin_per_lot > 0:
        lots_for_cap = balance * max_share / margin_per_lot
    else:
        lots_for_cap = balance * max_share / (contract_size * price)
    lots = min(lots_for_risk, lots_for_cap, volume_max)
    lots = math.floor(lots / volume_step + 1e-9) * volume_step
    if lots < volume_min:
        return 0.0
    return round(lots, 8)


def daily_limit_hit(start_equity: float, equity: float, limit_pct: float) -> bool:
    """True once equity has fallen limit_pct below where the day started."""
    if start_equity <= 0:
        return False
    return equity <= start_equity * (1 - limit_pct / 100)
