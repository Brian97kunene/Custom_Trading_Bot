"""
Stock analysis and forecast UI.

Install:  pip install streamlit yfinance pandas plotly
Run:      streamlit run app.py

Type a ticker, press Analyse. You get:
  - a plain-English summary and key numbers
  - a chart of the price with its moving averages
  - a one-month forecast, with its measured accuracy on past data
  - a price range from historical volatility
  - the result of a simple moving-average trend rule (optional)
"""
import datetime as dt
import hmac
import json
import os
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

from sma_crossover_backtest import CASH_RATE, backtest, max_drawdown
import exness_link as x
import instruments as ins
import strategy_runner as sr
from stock_analysis import HORIZON, analyse, forecast, forecast_path, outcome_stats, suggest

LOOKBACK_YEARS = 10

st.set_page_config(page_title="Stock Analysis & Forecast", layout="wide")


@st.cache_data(ttl=3600, show_spinner="Downloading prices...")
def load_prices(symbol: str) -> pd.Series:
    """Raises on failure. Exceptions are not cached, so a failed download is retried next time."""
    start = (dt.date.today() - dt.timedelta(days=365 * LOOKBACK_YEARS)).isoformat()
    for attempt in range(3):
        data = yf.download(symbol, start=start, auto_adjust=True, progress=False)
        if not data.empty:
            prices = data["Close"].squeeze().dropna()
            # Yahoo quotes JSE (.JO) stocks in South African cents; convert to rand
            return prices / 100 if symbol.endswith(".JO") else prices
        time.sleep(2 * (attempt + 1))
    raise LookupError(f"No price data for '{symbol}'. Check the name, or try again "
                      "in a minute if Yahoo Finance is not responding.")


def pct(x: float) -> str:
    return "n/a" if pd.isna(x) else f"{x:+.1%}"


def performance_chart(prices: pd.Series, path: pd.DataFrame) -> go.Figure:
    """Last year of price with moving averages, then the projected range for the next HORIZON days."""
    recent = prices.iloc[-252:]
    ma20 = prices.rolling(20).mean().iloc[-252:]
    ma50 = prices.rolling(50).mean().iloc[-252:]
    last_date, last_price = recent.index[-1], float(recent.iloc[-1])

    # Start the projection from the last actual price so the bands join the line
    x_fut = [last_date, *path.index]
    def joined(col):
        return [last_price, *path[col]]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=recent.index, y=recent, name="Price", line=dict(width=2)))
    fig.add_trace(go.Scatter(x=ma20.index, y=ma20, name="20-day avg", line=dict(width=1, dash="dot")))
    fig.add_trace(go.Scatter(x=ma50.index, y=ma50, name="50-day avg", line=dict(width=1, dash="dash")))
    fig.add_trace(go.Scatter(x=x_fut, y=joined("high_95"), line=dict(width=0), showlegend=False,
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x_fut, y=joined("low_95"), fill="tonexty", line=dict(width=0),
                             fillcolor="rgba(120,120,120,0.15)", name="95% range"))
    fig.add_trace(go.Scatter(x=x_fut, y=joined("high_68"), line=dict(width=0), showlegend=False,
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x_fut, y=joined("low_68"), fill="tonexty", line=dict(width=0),
                             fillcolor="rgba(120,120,120,0.30)", name="68% range"))
    fig.add_trace(go.Scatter(x=x_fut, y=[last_price, *path["median"]], name="Projection (no drift)",
                             line=dict(width=2, dash="dash")))
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10),
                      legend=dict(orientation="h", y=-0.15), hovermode="x unified")
    return fig


def summary_sentences(a: dict, f: dict) -> list[str]:
    """Plain-English reading of the numbers."""
    out = []
    trend = ("above its 50-day average, which points to an uptrend"
             if a["trend"] == "up" else
             "below its 50-day average, which points to a downtrend")
    out.append(f"The 20-day average is {trend}.")

    if a["rsi"] >= 70:
        out.append(f"Momentum (RSI {a['rsi']:.0f}) is high, so the price is overbought and may pull back.")
    elif a["rsi"] <= 30:
        out.append(f"Momentum (RSI {a['rsi']:.0f}) is low, so the price is oversold and may bounce.")
    else:
        out.append(f"Momentum (RSI {a['rsi']:.0f}) is neutral.")

    out.append(f"The price is {abs(a['from_high_52w']):.0%} below its 52-week high."
               if a["from_high_52w"] < -0.005 else "The price is at its 52-week high.")

    edge = f["model_accuracy"] - f["baseline_accuracy"]
    if pd.isna(edge) or edge < 0.02:
        out.append("The forecast model has no clear edge over a naive guess on past data, "
                   "so treat its probability as weak.")
    else:
        out.append(f"The forecast model beat a naive guess by {edge * 100:.0f} points on past data, "
                   "which is a modest signal, not a certainty.")
    return out


TRADE_PASSWORD = os.environ.get("TRADE_APP_PASSWORD", "")


def run_mt5(action, *args, **kwargs):
    """Connect to the demo terminal, run one action, disconnect. Shows errors, returns None on failure."""
    try:
        x.connect()
        return action(*args, **kwargs)
    except x.ExnessError as e:
        st.error(str(e))
        return None
    finally:
        x.disconnect()


@st.cache_data(ttl=600, show_spinner="Loading Exness symbols...")
def mt5_symbols() -> list[tuple[str, str]]:
    """(symbol, category) for every symbol on the demo account, sorted. Errors are not cached."""
    try:
        x.connect()
        out = []
        for s in x.mt5.symbols_get() or []:
            # Paths look like "Standard\Forex\AUDCADm": the second part is the category
            parts = s.path.replace("/", "\\").split("\\")
            cat = parts[1] if len(parts) > 1 else "Other"
            out.append((s.name, cat))
        return sorted(out)
    finally:
        x.disconnect()


def trade_section(analysed: str) -> None:
    """Demo order form. Same rules as the phone page: target % and trailing stop % are mandatory."""
    st.subheader("Place a demo trade")
    if not TRADE_PASSWORD:
        st.info("Trading is off. Set TRADE_APP_PASSWORD and restart the app to enable it here.")
        return
    if not st.session_state.get("trade_authed"):
        pw = st.text_input("Trading password", type="password", key="trade_pw")
        if st.button("Unlock trading", key="trade_unlock"):
            if hmac.compare_digest(pw.encode(), TRADE_PASSWORD.encode()):
                st.session_state["trade_authed"] = True
                st.rerun()
            else:
                st.error("Wrong password.")
        return

    try:
        all_syms = mt5_symbols()
    except x.ExnessError as e:
        st.error(str(e))
        return
    if not all_syms:
        return

    categories = ["All"] + sorted({cat for _, cat in all_syms})
    cat = st.selectbox("Filter by category", categories, key="trade_cat")
    symbols = [name for name, c in all_syms if cat == "All" or c == cat]

    # Pre-select the Exness symbol matching the analysed instrument (AAPL -> AAPLm)
    guess = analysed.strip().upper()
    default = next((i for i, s in enumerate(symbols) if s in (guess + "m", guess)), None)
    if default is None:
        default = symbols.index("XAUUSDm") if "XAUUSDm" in symbols else 0
    sym = st.selectbox(f"Exness symbol ({len(symbols)} in this category, type to search)",
                       options=symbols, index=default, key="trade_symbol")
    lots = st.number_input("Size (lots)", min_value=0.01, value=0.01, step=0.01, format="%.2f",
                           key="trade_lots")
    unit = st.radio("Target and trailing stop are entered as", ["Percent", "Price move"],
                    horizontal=True, key="trade_unit",
                    help="Percent: % of the entry price. Price move: the amount in the symbol's "
                         "quote currency (e.g. $50 on XAUUSD).")
    unit_label = "%" if unit == "Percent" else "price"
    target_val = st.number_input(f"Target profit ({unit_label})", min_value=0.0, value=0.0,
                                 step=0.1 if unit == "Percent" else 1.0, format="%.2f",
                                 key="trade_target",
                                 help="Take-profit: the trade closes when the price moves this far in your favour.")
    trail_val = st.number_input(f"Trailing stop ({unit_label})", min_value=0.0, value=0.0,
                                step=0.1 if unit == "Percent" else 1.0, format="%.2f",
                                key="trade_trail",
                                help="Stop-loss that follows the price, staying this far behind its best level.")
    st.caption("Every trade needs a target and a trailing stop. trade_manager.py must be running "
               "to keep the trailing stop moving.")

    quote = run_mt5(lambda: (x.mt5.symbol_select(sym, True), x.quote(sym))[1])
    if quote:
        st.caption(f"Live price: bid {quote[0]:,.3f} · ask {quote[1]:,.3f}")
    else:
        st.caption("No live price for this symbol right now (market may be closed).")

    side = st.radio("Direction", ["BUY", "SELL"], horizontal=True, key="trade_side",
                    help="BUY profits when the price rises. SELL (short) profits when it falls.")

    # Convert the entered values to percent of the reference price the order will use
    ref = None if not quote else (quote[1] if side == "BUY" else quote[0])
    if unit == "Percent":
        target_pct, trail_pct = target_val, trail_val
    elif ref:
        target_pct = target_val / ref * 100
        trail_pct = trail_val / ref * 100
    else:
        target_pct = trail_pct = 0.0  # no live price, so the conversion cannot be done

    if ref and target_pct > 0 and trail_pct > 0:
        sign = 1 if side == "BUY" else -1
        t_price = ref * (1 + sign * target_pct / 100)
        s_price = ref * (1 - sign * trail_pct / 100)
        st.caption(f"Preview from {ref:,.3f}: target {t_price:,.3f} "
                   f"({target_pct:+.2f}% price move), starting stop {s_price:,.3f} "
                   f"({trail_pct:.2f}% away).")

    rules_ok = target_pct > 0 and trail_pct > 0
    if not rules_ok:
        st.warning(f"Enter both a target and a trailing stop to enable {side}.")
    confirm = st.checkbox(f"I confirm a DEMO {side} of {lots:g} lot(s) of {sym}, "
                          f"target {target_val:g} {unit_label}, trailing stop {trail_val:g} {unit_label}",
                          disabled=not rules_ok, key="trade_confirm")
    if st.button(side.title(), type="primary", disabled=not (confirm and rules_ok), key="trade_buy"):
        place = x.place_buy_volume if side == "BUY" else x.place_sell_volume
        res = run_mt5(place, sym, lots, target_pct, trail_pct, source="dashboard")
        if res:
            (st.success if res.ok else st.error)(res.message)


@st.cache_data(ttl=300, show_spinner="Loading candles...")
def load_candles(symbol: str, interval: str, period: str) -> pd.DataFrame:
    """Open/high/low/close bars from Yahoo Finance. Raises LookupError if there is no data."""
    data = yf.download(symbol, period=period, interval=interval, auto_adjust=True, progress=False)
    if data is None or data.empty:
        raise LookupError(f"No {interval} candles for '{symbol}'. Intraday history is limited "
                          "(about 60 days for 5-minute candles).")
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    return data[["Open", "High", "Low", "Close"]].dropna()


def bot_state() -> dict:
    """What the live trader has saved: positions it opened and the start-of-day equity."""
    if not os.path.exists(sr.STATE_FILE):
        return {}
    with open(sr.STATE_FILE, encoding="utf-8") as f:
        return json.load(f)


def bot_filters_section(symbol: str) -> None:
    """The bot's entry and exit rules and their current status, drawn on a candlestick chart."""
    st.subheader("Bot filters")
    interval = st.radio("Candle size", ["5m", "1h", "1d"], index=0, horizontal=True, key="bot_interval",
                        help="5m matches the live trader. Yahoo keeps only about 60 days of 5-minute candles.")
    period = {"5m": "60d", "1h": "730d", "1d": "5y"}[interval]
    try:
        df = load_candles(symbol, interval, period)
    except LookupError as e:
        st.error(str(e))
        return
    df = df.iloc[:-1]                      # the last bar is still forming, so leave it out of the signals

    close = df["Close"]
    fast = close.rolling(sr.FAST).mean()
    slow = close.rolling(sr.SLOW).mean()
    cross_up = (fast.shift(1) <= slow.shift(1)) & (fast > slow)     # same rule as strategy_logic.crossover_signal
    cross_down = (fast.shift(1) >= slow.shift(1)) & (fast < slow)

    last_buy = df.index[cross_up.to_numpy()][-1] if cross_up.any() else None
    last_sell = df.index[cross_down.to_numpy()][-1] if cross_down.any() else None
    if last_buy is not None and (last_sell is None or last_buy > last_sell):
        last_event = f"BUY at {last_buy:%Y-%m-%d %H:%M}"
    elif last_sell is not None:
        last_event = f"SELL at {last_sell:%Y-%m-%d %H:%M}"
    else:
        last_event = "none in this window"

    trend = "Up (fast average above slow)" if fast.iloc[-1] > slow.iloc[-1] else "Down (fast average below slow)"
    state = bot_state()
    killed = os.path.exists(sr.KILL_FILE)
    open_positions = len(state.get("positions", {}))

    c1, c2, c3 = st.columns(3)
    c1.metric("Trend now", trend.split(" (")[0])
    c2.metric("Last crossover", last_event)
    c3.metric("Live trader positions", f"{open_positions} of {sr.MAX_OPEN}")

    with st.expander("The rules the bot follows", expanded=True):
        st.markdown(
            f"- **Buy:** the {sr.FAST}-bar average crosses above the {sr.SLOW}-bar average. "
            f"**Sell:** it crosses back below, and the bot closes its position.\n"
            f"- **Position size:** risks {sr.RISK_PCT:g}% of equity per trade, capped at "
            f"{x.MAX_POSITION_SHARE:.0%} of the balance as margin.\n"
            f"- **Stop-loss:** {sr.STOP_PCT:g}% below the entry price. **Take-profit:** {sr.TARGET_PCT:g}% above it. "
            f"The stop then trails the price (trade_manager.py).\n"
            f"- **Limits:** at most {sr.MAX_OPEN} open positions; no new entries after a "
            f"{sr.DAILY_LOSS_PCT:g}% fall in equity during one day.\n"
            f"- **Kill switch:** {'ON, no new entries (STOP_TRADING file present)' if killed else 'off'}."
        )
        st.caption(f"Candles: {interval}, {sr.FAST}/{sr.SLOW} moving averages. This chart shows the "
                   "rule on Yahoo Finance prices; the live trader uses Exness prices.")

    show = df.iloc[-300:]                   # keep the chart readable
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=show.index, open=show["Open"], high=show["High"],
                                 low=show["Low"], close=show["Close"], name="Price"))
    fig.add_trace(go.Scatter(x=show.index, y=fast.loc[show.index], name=f"{sr.FAST}-bar average",
                             line=dict(width=1.5)))
    fig.add_trace(go.Scatter(x=show.index, y=slow.loc[show.index], name=f"{sr.SLOW}-bar average",
                             line=dict(width=1.5, dash="dash")))
    ups, downs = show[cross_up.loc[show.index]], show[cross_down.loc[show.index]]
    fig.add_trace(go.Scatter(x=ups.index, y=ups["Low"] * 0.999, mode="markers", name="BUY signal",
                             marker=dict(symbol="triangle-up", size=12, color="#16a34a")))
    fig.add_trace(go.Scatter(x=downs.index, y=downs["High"] * 1.001, mode="markers", name="SELL signal",
                             marker=dict(symbol="triangle-down", size=12, color="#dc2626")))
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=10, b=10), xaxis_rangeslider_visible=False,
                      legend=dict(orientation="h", y=-0.12), hovermode="x unified")
    st.plotly_chart(fig, width="stretch")


# ---- Input ----
st.title("Stock Analysis & Forecast")
with st.form("ticker_form"):
    col_t, col_b = st.columns([4, 1])
    ticker = col_t.selectbox("Instrument (type to search, or type any symbol)",
                             options=ins.CATALOG, index=ins.CATALOG.index("AAPL"),
                             accept_new_options=True,
                             help="Stocks, currency pairs, metals, oil, crypto and indices. "
                                  "Anything not in the list can be typed in, e.g. NPN.JO or USDMXN.")
    col_b.write("")
    submitted = col_b.form_submit_button("Analyse", width="stretch", type="primary")

if not submitted and "ticker" not in st.session_state:
    st.info("Enter a ticker and press Analyse.")
    st.stop()

if submitted:
    st.session_state["ticker"] = ticker.strip()
ticker = st.session_state["ticker"]

try:
    symbol = ins.resolve(ticker)
    prices = load_prices(symbol)
    a = analyse(prices)
    f = forecast(prices)
except (LookupError, ValueError) as e:
    st.error(str(e))
    st.stop()

# ---- Headline ----
code = ins.quote_currency(symbol)
currency = {"USD": "$", "ZAR": "R "}.get(code, code + " ")   # prefix for prices
st.subheader(f"{symbol.replace('=X', '')}  ·  {currency}{ins.price_text(a['last_price'], symbol)}  ·  "
             f"as of {a['last_date'].date()}")
st.caption(f"{ins.kind(symbol).capitalize()}, quoted in {code}. Based on {len(prices):,} trading days "
           f"({a['years_of_data']:.1f} years). Not financial advice.")

left, right = st.columns([3, 2])

with left:
    for line in summary_sentences(a, f):
        st.markdown(f"- {line}")

    # ---- Suggestion (paper trading only: no orders are placed) ----
    s = suggest(a, f)
    label = {"BUY": "Suggestion: BUY", "HOLD": "Suggestion: HOLD (no trade)"}[s["signal"]]
    (st.success if s["signal"] == "BUY" else st.info)(label)
    for r in s["reasons"]:
        st.markdown(f"- {r}")
    if s["stop_loss"] is not None:
        st.markdown(f"- Stop-loss suggested at {currency}{ins.price_text(s['stop_loss'], symbol)} "
                    f"(about two monthly standard deviations below the price).")
    st.caption("Rule-based and tested only on past data. Not a recommendation to trade real money.")

with right:
    st.markdown(f"**Performance and projection** (next {HORIZON} trading days)")
    st.plotly_chart(performance_chart(prices, forecast_path(prices)), width="stretch")

    o = outcome_stats(prices)
    p1, p2 = st.columns(2)
    p1.metric(f"Model: chance of a rise", f"{f['prob_up']:.0%}",
              help="Forecast from the logistic model, trained on past data only.")
    p2.metric(f"Past: rose in {HORIZON} days", f"{o['p_up']:.0%}",
              help=f"Share of all past {HORIZON}-day windows that ended higher ({o['samples']:,} windows).")
    p3, p4 = st.columns(2)
    p3.metric(f"Past: up {o['move']:.1%}+ in {HORIZON} days", f"{o['p_gain']:.0%}",
              help="Share of past windows that rose by at least one standard deviation of "
                   "such moves for this instrument.")
    p4.metric(f"Past: down {o['move']:.1%}+ in {HORIZON} days", f"{o['p_loss']:.0%}")
    bands = forecast_path(prices).iloc[-1]
    cur = currency.replace("$", r"\$")  # escape so Streamlit does not read $...$ as LaTeX
    def px(v): return f"{cur}{ins.price_text(v, symbol)}"
    st.caption(f"Projected price in {HORIZON} days: "
               f"68% chance between {px(bands['low_68'])} and {px(bands['high_68'])}; "
               f"95% chance between {px(bands['low_95'])} and {px(bands['high_95'])}. "
               f"Past 90% range of {HORIZON}-day returns: {pct(o['p10_return'])} to {pct(o['p90_return'])}.")

# ---- Trading ----
trade_section(ticker)

# ---- Bot filters on a candlestick chart ----
bot_filters_section(symbol)

# ---- Trend rule backtest ----
with st.expander("What a moving-average trend rule would have done"):
    df = backtest(prices, cash_rate=CASH_RATE)
    n_trades = int(df["position"].diff().abs().sum())
    c1, c2 = st.columns(2)
    c1.metric("Buy & hold growth of 1 unit", f"{df['buy_hold'].iloc[-1]:.2f}")
    c2.metric("Trend rule growth of 1 unit", f"{df['strategy'].iloc[-1]:.2f}",
             help=f"Includes {CASH_RATE:.0%} a year earned while in cash, and a 0.2% cost per trade.")
    st.caption(f"Trend rule: {n_trades} trades. Max drawdown: buy & hold "
               f"{max_drawdown(df['buy_hold']):.0%}, trend rule {max_drawdown(df['strategy']):.0%}.")

st.warning("This is a statistical estimate from past prices. It does not know about news, "
           "earnings or the wider market, and it cannot predict the future reliably. "
           "Do not invest based on this page alone.")
