"""
Tests for strategy_logic.py. Run:  python test_strategy_logic.py
No broker needed.
"""
import strategy_logic as s


def test_crossover_buy_on_up_cross():
    # Flat then a jump: fast average crosses above slow on the last bar
    closes = [10.0] * 50 + [20.0]
    assert s.crossover_signal(closes, 5, 20) == "BUY"


def test_crossover_sell_on_down_cross():
    closes = [10.0] * 50 + [1.0]
    assert s.crossover_signal(closes, 5, 20) == "SELL"


def test_no_signal_when_trend_continues():
    closes = [float(i) for i in range(1, 80)]   # steady uptrend, fast already above slow
    assert s.crossover_signal(closes, 5, 20) is None


def test_no_signal_when_too_little_data():
    assert s.crossover_signal([1.0] * 10, 5, 20) is None


def test_position_size_respects_risk():
    # equity 10,000, risk 1% = 100. Price 1.0, stop 2% => stop distance 0.02.
    # units = 100 / 0.02 = 5000. contract 100000 => 0.05 lots. Notional cap is far above.
    lots = s.position_lots(equity=10_000, balance=10_000, price=1.0, stop_pct=2.0,
                           risk_pct=1.0, contract_size=100_000, volume_min=0.01,
                           volume_step=0.01, volume_max=100, max_share=1.0)
    assert abs(lots - 0.05) < 1e-9


def test_position_size_capped_by_notional_share():
    # Risk allows a large size, but max 10% of balance in notional caps it.
    lots = s.position_lots(equity=10_000, balance=10_000, price=1.0, stop_pct=2.0,
                           risk_pct=1.0, contract_size=100_000, volume_min=0.01,
                           volume_step=0.01, volume_max=100, max_share=0.10)
    # 10% of 10,000 = 1,000 notional; 1 lot of 100,000 units at 1.0 = 100,000 => 0.01 lots
    assert abs(lots - 0.01) < 1e-9


def test_margin_cap_allows_bigger_position_with_leverage():
    # Same risk-based size as before (0.05 lots), but the cap is now on margin.
    # Margin per lot 1,000 (1:100 leverage on 100,000 units at price 1.0 needs ~1,000).
    # 10% of 10,000 = 1,000 margin => up to 1 lot, so the risk rule (0.05 lots) decides.
    lots = s.position_lots(equity=10_000, balance=10_000, price=1.0, stop_pct=2.0,
                           risk_pct=1.0, contract_size=100_000, volume_min=0.01,
                           volume_step=0.01, volume_max=100, max_share=0.10,
                           margin_per_lot=1_000)
    assert abs(lots - 0.05) < 1e-9


def test_margin_cap_still_limits_size():
    # Margin cap binds: 10% of 2,000 = 200 margin => 0.2 lots at 1,000 margin per lot
    lots = s.position_lots(equity=10_000, balance=2_000, price=1.0, stop_pct=0.5,
                           risk_pct=50.0, contract_size=100_000, volume_min=0.01,
                           volume_step=0.01, volume_max=100, max_share=0.10,
                           margin_per_lot=1_000)
    assert abs(lots - 0.2) < 1e-9


def test_position_size_zero_when_below_minimum():
    lots = s.position_lots(equity=100, balance=100, price=1.0, stop_pct=2.0,
                           risk_pct=1.0, contract_size=100_000, volume_min=0.01,
                           volume_step=0.01, volume_max=100, max_share=0.10)
    assert lots == 0.0


def test_daily_limit():
    assert s.daily_limit_hit(10_000, 9_700, 3.0) is True
    assert s.daily_limit_hit(10_000, 9_800, 3.0) is False
    assert s.daily_limit_hit(0, 0, 3.0) is False


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(f"{len(tests)} tests passed")
