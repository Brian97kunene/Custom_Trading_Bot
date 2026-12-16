"""
Turn whatever the user types into a Yahoo Finance symbol, and describe its price format.

Covers US and JSE stocks, currency pairs, metals, energy, crypto and major indices.
Exness/MT5 suffixes ("m", as in XAUUSDm or AAPLm) are accepted and ignored.
"""
import re

# Friendly names -> Yahoo symbols
ALIASES = {
    "GOLD": "GC=F", "XAUUSD": "GC=F",
    "SILVER": "SI=F", "XAGUSD": "SI=F",
    "OIL": "CL=F", "BRENT": "BZ=F", "XTIUSD": "CL=F", "XBRUSD": "BZ=F",
    "NATGAS": "NG=F",
    "BTC": "BTC-USD", "BTCUSD": "BTC-USD",
    "ETH": "ETH-USD", "ETHUSD": "ETH-USD",
    "SPX": "^GSPC", "SP500": "^GSPC", "US500": "^GSPC",
    "NAS100": "^NDX", "US100": "^NDX", "NASDAQ": "^IXIC",
    "US30": "^DJI", "DOW": "^DJI",
    "GER40": "^GDAXI", "DAX": "^GDAXI",
    "UK100": "^FTSE", "FTSE": "^FTSE",
    "JP225": "^N225", "NIKKEI": "^N225",
}

# Shown in the dropdown (any other symbol can still be typed in)
CATALOG = [
    # US stocks
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "NFLX", "AMD", "KO", "JPM",
    # JSE stocks
    "NPN.JO", "SBK.JO", "FSR.JO", "MTN.JO", "AGL.JO", "BHP.JO", "SOL.JO",
    # Currency pairs
    "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCHF", "USDCAD", "NZDUSD",
    "EURGBP", "EURJPY", "GBPJPY", "USDZAR", "EURZAR", "GBPZAR",
    # Metals and energy
    "XAUUSD", "XAGUSD", "OIL", "BRENT", "NATGAS",
    # Crypto
    "BTCUSD", "ETHUSD",
    # Indices
    "SPX", "NAS100", "US30", "GER40", "UK100", "JP225",
]

# ISO currency codes that Yahoo prices as "XXXYYY=X"
FX_CODES = {"USD", "EUR", "GBP", "JPY", "CHF", "AUD", "NZD", "CAD", "ZAR", "SEK", "NOK",
            "DKK", "MXN", "SGD", "HKD", "TRY", "CNH", "PLN", "CZK", "HUF"}

# Exness-style symbols with the trailing "m" or ".raw" etc.
_BROKER_SUFFIX = re.compile(r"(m|\.raw|\.pro|\.ecn)$", re.IGNORECASE)


def resolve(user_input: str) -> str:
    """Return the Yahoo Finance symbol for what the user typed."""
    s = user_input.strip().upper()
    if not s:
        raise ValueError("Enter an instrument, e.g. AAPL, EURUSD, XAUUSD or BTCUSD.")
    if s in ALIASES:
        return ALIASES[s]
    if s.startswith("^") or "=" in s or "-" in s and s.endswith("USD"):
        return s
    if s.endswith(".JO"):
        return s
    # Strip the broker suffix only when what is left is a known name
    base = _BROKER_SUFFIX.sub("", s)
    if base in ALIASES:
        return ALIASES[base]
    if len(base) == 6 and base[:3] in FX_CODES and base[3:] in FX_CODES:
        return f"{base}=X"
    return base


def kind(symbol: str) -> str:
    if symbol.endswith(".JO"):
        return "JSE stock"
    if symbol.endswith("=X"):
        return "currency pair"
    if symbol.endswith("=F"):
        return "commodity future"
    if symbol.endswith("-USD"):
        return "crypto"
    if symbol.startswith("^"):
        return "index"
    return "US stock / ETF"


def quote_currency(symbol: str) -> str:
    """The currency prices are quoted in, as a short code for display."""
    if symbol.endswith(".JO"):
        return "ZAR"
    if symbol.endswith("=X"):
        return symbol[3:6]
    if symbol.endswith("-USD") or symbol.endswith("=F") or symbol.startswith("^"):
        return "USD"
    return "USD"


def price_text(value: float, symbol: str) -> str:
    """Format a price with enough decimals for its size (FX rates need more than stocks)."""
    decimals = 4 if abs(value) < 10 else 2
    if symbol.endswith("=X") and abs(value) >= 10:
        decimals = 3  # e.g. USDJPY 162.177
    return f"{value:,.{decimals}f}"
