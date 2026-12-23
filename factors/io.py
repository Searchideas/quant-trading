"""Shared CSV loaders for factor inputs."""

from __future__ import annotations

import pandas as pd

from config import normalize_market
from paths import get_paths


def load_price_data(market: str | None = None) -> pd.DataFrame:
    from factors.point_in_time import local_session_prices

    raw_dir, _ = get_paths(market)
    prices = pd.read_csv(raw_dir / "price_data.csv", index_col=0, parse_dates=True)
    prices.index.name = "Date"
    return local_session_prices(prices)


def load_valuation_prices(market: str | None = None) -> pd.DataFrame:
    """Split-adjusted closes used for book-to-price and dividend yield."""
    from factors.point_in_time import local_session_prices

    raw_dir, _ = get_paths(market)
    path = raw_dir / "valuation_price.csv"
    if not path.exists():
        return load_price_data(market)
    prices = pd.read_csv(path, index_col=0, parse_dates=True)
    prices.index.name = "Date"
    return local_session_prices(prices)


def load_market_caps(market: str | None = None) -> pd.DataFrame:
    raw_dir, _ = get_paths(market)
    path = raw_dir / "market_cap.csv"
    if not path.exists():
        return pd.DataFrame()
    caps = pd.read_csv(path, index_col=0, parse_dates=True)
    caps.index.name = "Date"
    return caps


def load_shares(market: str | None = None) -> pd.DataFrame:
    raw_dir, _ = get_paths(market)
    path = raw_dir / "shares_data.csv"
    if not path.exists():
        return pd.DataFrame()
    shares = pd.read_csv(path, index_col=0, parse_dates=True)
    shares.index.name = "Date"
    return shares


def load_book_data(market: str | None = None) -> pd.DataFrame:
    raw_dir, _ = get_paths(market)
    book = pd.read_csv(raw_dir / "book_data.csv", index_col=0, parse_dates=True)
    book.index.name = "Date"
    return book


def load_categorizations(market: str | None = None) -> pd.DataFrame:
    raw_dir, _ = get_paths(market)
    return pd.read_csv(raw_dir / "categorizations_data.csv", index_col=0)


def keep_sector_names(frame: pd.DataFrame, categorizations: pd.DataFrame) -> pd.DataFrame:
    """Drop price columns that are not in the sector file.

    Index members can sit in the price file without joining the factor book.
    """
    columns = [column for column in frame.columns if column in categorizations.index]
    return frame.loc[:, columns]


def keep_factor_columns(frame: pd.DataFrame, categorizations: pd.DataFrame) -> pd.DataFrame:
    kept = []
    for column in frame.columns:
        ticker, _, _factor = str(column).rpartition("_")
        if ticker in categorizations.index:
            kept.append(column)
    return frame.loc[:, kept]

def load_dividend_data(market: str | None = None) -> pd.DataFrame:
    raw_dir, _ = get_paths(market)
    return pd.read_csv(raw_dir / "dividend_data.csv", index_col=0, parse_dates=True)
