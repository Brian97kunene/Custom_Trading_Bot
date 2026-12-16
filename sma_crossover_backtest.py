"""
Simple moving-average crossover backtest.
Rule: hold the stock when the 20-day average is above the 50-day average, otherwise sit in cash.

Install:  pip install yfinance pandas
Run:      python sma_crossover_backtest.py
"""
import pandas as pd
import yfinance as yf

# ---- Settings ----
TICKER = "NPN.JO"        # Naspers on the JSE (Yahoo uses the .JO suffix)
START = "2018-01-01"
FAST, SLOW = 20, 50      # moving-average windows in trading days
COST = 0.002             # 0.2% cost per trade (brokerage + spread), adjust for your broker
CASH_RATE = 0.07         # annual return earned while in cash (money-market rate, assumed), compounded daily
TRADING_DAYS = 252       # trading days per year, used to convert CASH_RATE to a daily rate


def backtest(prices: pd.Series, fast: int = FAST, slow: int = SLOW, cost: float = COST,
             cash_rate: float = CASH_RATE) -> pd.DataFrame:
    df = pd.DataFrame({"price": prices})

    # 1. Indicators
    df["fast"] = df["price"].rolling(fast).mean()
    df["slow"] = df["price"].rolling(slow).mean()

    # 2. Signal: 1 = in the market, 0 = in cash
    df["signal"] = (df["fast"] > df["slow"]).astype(int)

    # 3. Act on TOMORROW's price, never today's (avoids look-ahead bias)
    df["position"] = df["signal"].shift(1).fillna(0)

    # 4. Returns
    df["market_ret"] = df["price"].pct_change().fillna(0)
    trades = df["position"].diff().abs().fillna(0)          # 1 whenever we buy or sell
    cash_daily = (1 + cash_rate) ** (1 / TRADING_DAYS) - 1  # annual rate -> daily rate
    df["cash_ret"] = (1 - df["position"]) * cash_daily      # earned only while in cash
    df["strategy_ret"] = (df["position"] * df["market_ret"]
                          + df["cash_ret"]
                          - trades * cost)

    # 5. Growth of R1
    df["buy_hold"] = (1 + df["market_ret"]).cumprod()
    df["strategy"] = (1 + df["strategy_ret"]).cumprod()
    return df


def max_drawdown(equity: pd.Series) -> float:
    return (equity / equity.cummax() - 1).min()


if __name__ == "__main__":
    data = yf.download(TICKER, start=START, auto_adjust=True, progress=False)
    prices = data["Close"].squeeze().dropna()

    df = backtest(prices)
    n_trades = int(df["position"].diff().abs().sum())

    print(f"{TICKER}  {df.index[0].date()} to {df.index[-1].date()}")
    print(f"Buy & hold : R1 -> R{df['buy_hold'].iloc[-1]:.2f}   max drawdown {max_drawdown(df['buy_hold']):.0%}")
    print(f"Strategy   : R1 -> R{df['strategy'].iloc[-1]:.2f}   max drawdown {max_drawdown(df['strategy']):.0%}")
    print(f"Trades     : {n_trades}")
