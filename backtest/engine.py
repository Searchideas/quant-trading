from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.costs import ACCOUNT_CURRENCY, trade_cost
from factors.point_in_time import local_session_prices


class BacktestEngine:
    def __init__(
        self,
        prices: pd.DataFrame,
        weights: pd.DataFrame,
        initial_capital: float = 100_000.0,
        market: str = "us",
    ):
        self.prices = local_session_prices(prices)
        self.weights = weights.reindex(
            index=self.prices.index, columns=self.prices.columns
        ).fillna(0.0)
        self.initial_capital = initial_capital
        self.market = market if market in ACCOUNT_CURRENCY else "us"

    def run(self) -> pd.DataFrame:
        """Hold shares between target changes and mark a missing price at the last close.

        The row is the signal at that close. The order is filled at the next
        close, and that fill earns the close after that. A target that does
        not change is not traded back to the original weights every day.
        """
        prices = self.prices
        marks = prices.ffill()
        dates = prices.index
        columns = prices.columns
        shares = pd.Series(0.0, index=columns)
        cash = float(self.initial_capital)
        last_signal = None
        previous_equity = float(self.initial_capital)
        held_value_at_open = 0.0
        rows = []

        for i, day in enumerate(dates):
            mark = marks.loc[day]
            held_value = 0.0
            for ticker in columns:
                quantity = float(shares[ticker])
                if quantity == 0:
                    continue
                price = mark[ticker]
                if pd.isna(price) or float(price) <= 0:
                    raise ValueError(f"{ticker} is held on {day.date()} and has no price to mark.")
                held_value += quantity * float(price)
            equity_marked = cash + held_value
            # Gross is the price move of the shares held overnight. Costs are
            # taken out of the net return, not out of this price move.
            gross = 0.0 if i == 0 or held_value_at_open <= 0 else held_value / held_value_at_open - 1.0

            cost = 0.0
            traded = 0.0
            if i >= 1:
                signal = self.weights.iloc[i - 1]
                changed = last_signal is None or not signal.equals(last_signal)
                if changed and float(signal.abs().sum()) > 0:
                    equity_for_trade = equity_marked
                    target_shares = pd.Series(0.0, index=columns)
                    for ticker in columns:
                        weight = float(signal[ticker])
                        price = mark[ticker]
                        if weight == 0:
                            continue
                        if pd.isna(price) or float(price) <= 0:
                            continue
                        target_shares[ticker] = weight * equity_for_trade / float(price)
                    for ticker in columns:
                        delta = float(target_shares[ticker] - shares[ticker])
                        if abs(delta) < 1e-12:
                            continue
                        price = mark[ticker]
                        if pd.isna(price) or float(price) <= 0:
                            continue
                        trade_value = abs(delta) * float(price)
                        side = "buy" if delta > 0 else "sell"
                        cost += trade_cost(abs(delta), trade_value, side, day, self.market)
                        traded += trade_value
                        cash -= delta * float(price)
                    cash -= cost
                    shares = target_shares
                    last_signal = signal.copy()
                elif changed:
                    # A flat target sells the book.
                    for ticker in columns:
                        quantity = float(shares[ticker])
                        if quantity == 0:
                            continue
                        price = mark[ticker]
                        if pd.isna(price) or float(price) <= 0:
                            continue
                        trade_value = abs(quantity) * float(price)
                        cost += trade_cost(quantity, trade_value, "sell", day, self.market)
                        traded += trade_value
                        cash += quantity * float(price)
                    cash -= cost
                    shares = pd.Series(0.0, index=columns)
                    last_signal = signal.copy()

            held_value = 0.0
            for ticker in columns:
                quantity = float(shares[ticker])
                if quantity == 0:
                    continue
                price = mark[ticker]
                held_value += quantity * float(price)
            equity = cash + held_value
            net = 0.0 if i == 0 else equity / previous_equity - 1.0
            # The opening session has no fill yet. Keep the starting capital.
            if i == 0:
                equity = float(self.initial_capital)
                net = 0.0
            rows.append(
                {
                    "return": net,
                    "gross_return": gross if i else 0.0,
                    "equity": equity,
                    "cost_sgd": cost,
                    "cost": cost,
                    "currency": ACCOUNT_CURRENCY[self.market],
                    "turnover": (traded / previous_equity / 2.0) if previous_equity else 0.0,
                    "n_names": int((shares > 0).sum()),
                }
            )
            previous_equity = equity
            held_value_at_open = held_value

        result = pd.DataFrame(rows, index=dates)
        return result.dropna(subset=["return"])
