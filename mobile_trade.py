"""
Phone-friendly trading page for the Exness DEMO account.

Run on the PC (PowerShell, from this folder):
    $env:TRADE_APP_PASSWORD = "choose-a-long-password"
    streamlit run mobile_trade.py --server.address 0.0.0.0 --server.port 8502 --server.headless true

On the phone (same Wi-Fi only): open http://<this PC's local IP>:8502

Security: this page can place orders. It needs TRADE_APP_PASSWORD, and it only works
on a demo account (exness_link.connect() refuses anything else). Do not expose the port
to the internet, and do not port-forward it on your router.
"""
import hmac
import os

import streamlit as st

import exness_link as x

st.set_page_config(page_title="Trade", layout="centered")

# Large, touch-friendly controls
st.markdown("""
<style>
button[kind="primary"], button[kind="secondary"] { min-height: 3rem; font-size: 1.05rem; }
div[data-testid="stMetricValue"] { font-size: 1.4rem; }
</style>
""", unsafe_allow_html=True)


# ---- Password gate ----
PASSWORD = os.environ.get("TRADE_APP_PASSWORD", "")
if not PASSWORD:
    st.error("TRADE_APP_PASSWORD is not set on the PC. Set it and restart the app.")
    st.stop()

if not st.session_state.get("authed"):
    st.title("Trade (demo)")
    pw = st.text_input("Password", type="password")
    if st.button("Unlock", type="primary", width="stretch"):
        if hmac.compare_digest(pw.encode(), PASSWORD.encode()):
            st.session_state["authed"] = True
            st.rerun()
        else:
            st.error("Wrong password.")
    st.stop()


def run_mt5(action, *args, **kwargs):
    """Connect, run one action, disconnect. Returns the action's result or shows the error."""
    try:
        x.connect()
        return action(*args, **kwargs)
    except x.ExnessError as e:
        st.error(str(e))
        return None
    finally:
        x.disconnect()


def money(v: float) -> str:
    return f"{v:,.2f}"


st.title("Trade (demo)")

# ---- Account ----
acc = run_mt5(x.account_summary)
if acc:
    c1, c2 = st.columns(2)
    c1.metric("Balance", f"{money(acc['balance'])} {acc['currency']}")
    c2.metric("Equity", f"{money(acc['equity'])} {acc['currency']}")
    st.caption(f"{acc['server']} · demo account {acc['login']}")

if st.button("Refresh", width="stretch"):
    st.rerun()

# ---- Open positions ----
st.subheader("Open trades")
positions = run_mt5(x.open_positions) or []
if not positions:
    st.info("No open trades.")

for p in positions:
    with st.container(border=True):
        pnl_color = "green" if p["profit"] >= 0 else "red"
        st.markdown(f"**{p['symbol']}** · {p['side']} {p['volume']:g} lot · "
                    f"open {p['open']:,.3f} · now {p['price']:,.3f}")
        st.markdown(f"P/L: :{pnl_color}[**{p['profit']:+.2f}**] · "
                    f"stop-loss: {p['sl'] if p['sl'] else 'none'}")

        close_key = f"confirm_close_{p['ticket']}"
        if not st.session_state.get(close_key):
            if st.button("Close trade", key=f"close_{p['ticket']}", width="stretch"):
                st.session_state[close_key] = True
                st.rerun()
        else:
            st.warning("Close this trade at the current price?")
            col_a, col_b = st.columns(2)
            if col_a.button("Yes, close", key=f"yes_{p['ticket']}", type="primary", width="stretch"):
                res = run_mt5(x.close_position, p["ticket"])
                st.session_state[close_key] = False
                if res:
                    (st.success if res.ok else st.error)(res.message)
                if res and res.ok:
                    st.rerun()
            if col_b.button("Cancel", key=f"no_{p['ticket']}", width="stretch"):
                st.session_state[close_key] = False
                st.rerun()

        with st.expander("Change stop-loss"):
            new_sl = st.number_input("New stop-loss price", min_value=0.0,
                                     value=float(p["sl"] or 0.0), step=0.5,
                                     key=f"sl_{p['ticket']}")
            if st.button("Set stop-loss", key=f"setsl_{p['ticket']}", width="stretch"):
                res = run_mt5(x.modify_stop, p["ticket"], new_sl)
                if res:
                    (st.success if res.ok else st.error)(res.message)

# ---- New trade ----
st.subheader("Buy")
@st.cache_data(ttl=600, show_spinner="Loading symbols...")
def all_symbols() -> list[str]:
    """Every symbol on the account, sorted. Errors are not cached."""
    try:
        x.connect()
        return sorted(s.name for s in (x.mt5.symbols_get() or []))
    finally:
        x.disconnect()


try:
    symbol_names = all_symbols()
except x.ExnessError as e:
    st.error(str(e))
    symbol_names = []

if not symbol_names:
    st.stop()

default_index = symbol_names.index("XAUUSDm") if "XAUUSDm" in symbol_names else 0
symbol = st.selectbox("MT5 symbol (type to search)", options=symbol_names, index=default_index,
                      help="Every symbol on this account. Start typing to search, e.g. BTC or AAPL.")
lots = st.number_input("Size (lots)", min_value=0.01, value=0.01, step=0.01, format="%.2f")
target_pct = st.number_input("Target profit (%)", min_value=0.0, max_value=100.0, value=0.0,
                             step=0.1, format="%.2f",
                             help="Take-profit: the trade closes when the price rises this % above entry.")
trail_pct = st.number_input("Trailing stop (%)", min_value=0.0, max_value=99.0, value=0.0,
                            step=0.1, format="%.2f",
                            help="Stop-loss that follows the price up, staying this % below it.")
st.caption("Every trade needs both a target and a trailing stop. The trailing stop is kept "
           "moving by trade_manager.py, which must be running.")

def live_quote(sym: str):
    """Bid/ask for the symbol, or None when the market is closed (no error shown)."""
    try:
        x.connect()
        x.mt5.symbol_select(sym, True)
        return x.quote(sym)
    except x.ExnessError:
        return None
    finally:
        x.disconnect()


quote = live_quote(symbol) if symbol else None
if quote:
    st.caption(f"Live price: bid {quote[0]:,.3f} · ask {quote[1]:,.3f}")
elif symbol:
    st.caption("No live price for this symbol right now (market may be closed).")

side = st.radio("Direction", ["BUY", "SELL"], horizontal=True,
                help="BUY profits when the price rises. SELL (short) profits when it falls.")
rules_ok = target_pct > 0 and trail_pct > 0
if not rules_ok:
    st.warning(f"Enter both a target % and a trailing stop % to enable {side}.")
confirm_buy = st.checkbox(f"I confirm a DEMO {side} of {lots:g} lot(s) of {symbol}, "
                          f"target {'+' if side == 'BUY' else '-'}{target_pct:g}%, "
                          f"trailing stop {trail_pct:g}%",
                          disabled=not rules_ok)
if st.button(side.title(), type="primary", disabled=not (confirm_buy and rules_ok), width="stretch"):
    place = x.place_buy_volume if side == "BUY" else x.place_sell_volume
    res = run_mt5(place, symbol, lots, target_pct, trail_pct)
    if res:
        (st.success if res.ok else st.error)(res.message)
