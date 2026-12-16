"""
Simulated (paper) trading account. No real orders are placed and no broker is contacted.

Rules enforced here, so they are the same once a real broker is connected:
  - a single position may not exceed MAX_POSITION of total equity
  - a buy must fit within available cash
  - a sell closes the whole position
"""
from dataclasses import dataclass, field

MAX_POSITION = 0.10     # at most 10% of equity in one stock


@dataclass
class PaperAccount:
    cash: float = 100_000.0
    positions: dict = field(default_factory=dict)   # ticker -> {"qty": int, "entry": float}
    log: list = field(default_factory=list)

    def equity(self, prices: dict) -> float:
        """Cash plus the market value of every position, at the prices given."""
        return self.cash + sum(p["qty"] * prices.get(t, p["entry"])
                               for t, p in self.positions.items())

    def buy(self, ticker: str, price: float, prices: dict, note: str = "") -> int:
        """Buy as many shares as the position limit and available cash allow. Returns shares bought."""
        if ticker in self.positions:
            raise ValueError(f"Already holding {ticker}.")
        equity = self.equity({**prices, ticker: price})
        max_value = min(MAX_POSITION * equity, self.cash)
        qty = int(max_value // price)
        if qty <= 0:
            raise ValueError("Not enough cash or the position limit is too small for one share.")
        self.cash -= qty * price
        self.positions[ticker] = {"qty": qty, "entry": price}
        self.log.append(("BUY", ticker, qty, price, note))
        return qty

    def sell(self, ticker: str, price: float, note: str = "") -> None:
        """Close the whole position in a ticker."""
        if ticker not in self.positions:
            raise ValueError(f"Not holding {ticker}.")
        pos = self.positions.pop(ticker)
        self.cash += pos["qty"] * price
        self.log.append(("SELL", ticker, pos["qty"], price, note))
