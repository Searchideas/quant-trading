"""Point-in-time book equity, share counts, and market caps.

US equity comes from SEC company facts and is dated on the filing date.
Share counts come from the Yahoo share history, which still covers the
test window. A figure is never filled backward, and today's market cap is
never written onto an earlier session.

Singapore has no SEC filing file here. Yahoo statements are used only after
a filing lag, and only from the first statement Yahoo actually returns.
"""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from factors.fundamentals import ANNUAL_FILING_LAG_DAYS, QUARTERLY_FILING_LAG_DAYS

SEC_USER_AGENT = "quant-trading-research taijinyao1996@hotmail.com"
SEC_PAUSE_SECONDS = 0.12
# A filing can arrive after the close. Use the figure from the next calendar day.
FILING_USE_LAG_DAYS = 1
CLASS_B_TICKERS = {"BRK-B", "BRK.B"}
CLASS_B_PER_CLASS_A = 1500.0
FORMS = {"10-K", "10-Q", "10-K/A", "10-Q/A", "20-F", "40-F", "6-K"}
# The ticker file points at the current filer. These successors started filing
# after the listed company already had an earlier CIK. Predecessor figures are
# used only before the successor's first equity date.
PREDECESSOR_CIK = {
    "0002115436": "0000034088",  # XOM, Exxon Mobil Corporation
    "0001744489": "0001001039",  # DIS, earlier Walt Disney filer
    "0002012383": "0001364742",  # BLK, BlackRock Finance
    "0001730168": "0001649338",  # AVGO, Broadcom Ltd
    "0001835632": "0001058057",  # MRVL, Marvell Technology Group
}


def _sec_json(url: str) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": SEC_USER_AGENT})
    with urllib.request.urlopen(request, timeout=90) as response:
        return json.loads(response.read().decode())


def sec_ticker_map() -> dict[str, str]:
    """Yahoo-style ticker to zero-padded CIK."""
    payload = _sec_json("https://www.sec.gov/files/company_tickers.json")
    mapping = {}
    for row in payload.values():
        ticker = str(row["ticker"]).upper().replace(".", "-")
        mapping[ticker] = f"{int(row['cik_str']):010d}"
    return mapping


def _facts(company: dict, namespace: str, concept: str) -> list[dict]:
    block = company.get("facts", {}).get(namespace, {}).get(concept)
    if not block:
        return []
    rows = []
    for unit_rows in block.get("units", {}).values():
        rows.extend(unit_rows)
    return rows


def _usable(rows: list[dict]) -> list[dict]:
    kept = []
    for row in rows:
        form = str(row.get("form") or "")
        if form not in FORMS:
            continue
        if row.get("val") is None or not row.get("filed") or not row.get("end"):
            continue
        kept.append(row)
    return kept


def pit_levels(rows: list[dict]) -> pd.Series:
    """Latest reported level, dated on the day after each filing.

    A later filing can restate an earlier period. The restatement is used
    only from its own filing date. The value on a date is the figure for
    the most recent period end that has already been filed.
    """
    usable = _usable(rows)
    if not usable:
        return pd.Series(dtype=float)
    frame = pd.DataFrame(usable)
    frame["filed"] = pd.to_datetime(frame["filed"])
    frame["end"] = pd.to_datetime(frame["end"])
    frame["val"] = pd.to_numeric(frame["val"], errors="coerce")
    frame = frame.dropna(subset=["val"]).sort_values(["filed", "end"])
    known: dict[pd.Timestamp, float] = {}
    points = {}
    for filed, group in frame.groupby("filed", sort=True):
        for end, value in zip(group["end"], group["val"]):
            known[pd.Timestamp(end)] = float(value)
        latest_end = max(known)
        available = pd.Timestamp(filed) + pd.Timedelta(days=FILING_USE_LAG_DAYS)
        points[available] = known[latest_end]
    series = pd.Series(points, dtype=float).sort_index()
    series = series[~series.index.duplicated(keep="last")]
    return series


def combine_equity_concepts(parent: pd.Series, including: pd.Series) -> pd.Series:
    """Keep parent equity while that tag is filed. Fill only outside that span.

    Some companies stop tagging StockholdersEquity and keep filing equity that
    includes noncontrolling interest. The other tag is ignored on dates inside
    the parent span, because the two figures can differ.
    """
    if parent.empty:
        return including
    if including.empty:
        return parent
    early = including[including.index < parent.index.min()]
    late = including[including.index > parent.index.max()]
    combined = pd.concat([early, parent, late]).sort_index()
    return combined[~combined.index.duplicated(keep="last")]


def splice_before(later: pd.Series, earlier: pd.Series) -> pd.Series:
    """Use ``earlier`` only on dates before ``later`` starts. No backward fill."""
    if earlier.empty:
        return later
    if later.empty:
        return earlier
    prefix = earlier[earlier.index < later.index.min()]
    if prefix.empty:
        return later
    combined = pd.concat([prefix, later]).sort_index()
    return combined[~combined.index.duplicated(keep="last")]


def sec_equity(company: dict) -> pd.Series:
    parent = pit_levels(_facts(company, "us-gaap", "StockholdersEquity"))
    including = pit_levels(
        _facts(company, "us-gaap", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest")
    )
    equity = combine_equity_concepts(parent, including)
    partners = pit_levels(_facts(company, "us-gaap", "PartnersCapital"))
    return splice_before(equity, partners)


def sec_shares(company: dict) -> pd.Series:
    series = pit_levels(_facts(company, "dei", "EntityCommonStockSharesOutstanding"))
    if series.empty:
        series = pit_levels(_facts(company, "us-gaap", "CommonStockSharesOutstanding"))
    return series


def sec_weighted_shares(company: dict) -> pd.Series:
    """Filed basic weighted-average shares. Used only when period-end shares are missing."""
    return pit_levels(_facts(company, "us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic"))


def load_sec_company(cik: str) -> dict:
    time.sleep(SEC_PAUSE_SECONDS)
    return _sec_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json")


def _naive_index(index) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(pd.to_datetime(index))
    if idx.tz is not None:
        idx = idx.tz_convert(None)
    return idx.normalize()


def yahoo_share_history(symbol: str) -> pd.Series:
    """Share counts as Yahoo stored them, indexed by the observation date."""
    try:
        shares = yf.Ticker(symbol).get_shares_full(start="2010-01-01")
    except Exception as exc:
        print(f"{symbol} shares: {exc}")
        return pd.Series(dtype=float)
    if shares is None or len(shares) == 0:
        return pd.Series(dtype=float)
    if isinstance(shares, pd.DataFrame):
        shares = shares.iloc[:, 0]
    shares = pd.to_numeric(shares, errors="coerce").dropna()
    shares.index = _naive_index(shares.index)
    shares = shares[~shares.index.duplicated(keep="last")].sort_index()
    shares = shares[shares > 0]
    return shares


def yahoo_splits(symbol: str) -> pd.Series:
    try:
        splits = yf.Ticker(symbol).splits
    except Exception:
        return pd.Series(dtype=float)
    if splits is None or len(splits) == 0:
        return pd.Series(dtype=float)
    splits = pd.to_numeric(splits, errors="coerce").dropna()
    splits.index = _naive_index(splits.index)
    return splits[splits > 0].sort_index()


def split_adjust_shares(shares: pd.Series, splits: pd.Series) -> pd.Series:
    """Put an as-reported share count onto the latest split basis.

    Yahoo closes are split-adjusted. A share count observed before a later
    split is multiplied by every split that happens after that observation.
    """
    if shares.empty:
        return shares
    adjusted = shares.astype(float).copy()
    if splits is None or splits.empty:
        return adjusted
    for stamp, ratio in splits.items():
        adjusted.loc[adjusted.index < pd.Timestamp(stamp)] *= float(ratio)
    return adjusted


def class_b_equivalent(symbol: str, shares: pd.Series) -> pd.Series:
    """Berkshire Class A counts cannot be divided into the Class B price."""
    if symbol not in CLASS_B_TICKERS or shares.empty:
        return shares
    if float(shares.median()) < 50_000_000:
        return shares * CLASS_B_PER_CLASS_A
    return shares


def shares_cover_window(shares: pd.Series, start: pd.Timestamp) -> bool:
    if shares.empty:
        return False
    return bool(shares.index.min() <= start + pd.Timedelta(days=45))


def choose_share_history(
    symbol: str,
    yahoo_shares: pd.Series,
    sec_share_series: pd.Series,
    splits: pd.Series,
    start: pd.Timestamp,
) -> pd.Series:
    """Prefer the share history that still exists during the test window."""
    yahoo = class_b_equivalent(symbol, split_adjust_shares(yahoo_shares, splits))
    sec = class_b_equivalent(symbol, split_adjust_shares(sec_share_series, splits))
    if shares_cover_window(yahoo, start):
        return yahoo
    if shares_cover_window(sec, start):
        return sec
    if not yahoo.empty:
        return yahoo
    return sec


def download_valuation_prices(symbols: list[str], start_date: str) -> pd.DataFrame:
    """Split-adjusted closes that are not reduced for dividends."""
    data = yf.download(
        symbols,
        start=start_date,
        end=pd.Timestamp.today().normalize(),
        auto_adjust=False,
        progress=False,
    )
    if data is None or data.empty:
        return pd.DataFrame()
    close = data["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame()
        close.columns = symbols[:1]
    close.index = _naive_index(close.index)
    close = close.dropna(axis=1, how="all").dropna(axis=0, how="all")
    close.index.name = "Date"
    return close.sort_index()


def local_session_prices(prices: pd.DataFrame, min_coverage: float = 0.5) -> pd.DataFrame:
    """Drop a session when most names on this market have no price."""
    if prices.empty:
        return prices
    coverage = prices.notna().mean(axis=1)
    kept = prices.loc[coverage >= min_coverage].copy()
    kept.index.name = prices.index.name or "Date"
    return kept


def _yahoo_statement_row(symbol: str, names: tuple[str, ...]) -> pd.Series:
    """One statement row, dated after a filing lag. No figure is invented."""
    ticker = yf.Ticker(symbol)
    pieces = []
    for attr, lag in (
        ("quarterly_balance_sheet", QUARTERLY_FILING_LAG_DAYS),
        ("balance_sheet", ANNUAL_FILING_LAG_DAYS),
    ):
        try:
            frame = getattr(ticker, attr)
        except Exception as exc:
            print(f"{symbol} {attr}: {exc}")
            continue
        if frame is None or frame.empty:
            continue
        row = None
        for name in names:
            if name in frame.index:
                row = frame.loc[name]
                break
        if row is None:
            continue
        values = pd.to_numeric(row, errors="coerce").dropna()
        if values.empty:
            continue
        values.index = _naive_index(values.index) + pd.Timedelta(days=lag)
        pieces.append(values)
    if not pieces:
        return pd.Series(dtype=float)
    combined = pd.concat(pieces).sort_index()
    return combined[~combined.index.duplicated(keep="last")]


def _yahoo_statement_equity(symbol: str) -> pd.Series:
    """Statement equity, dated after a filing lag. No figure is invented."""
    return _yahoo_statement_row(
        symbol,
        (
            "Common Stock Equity",
            "Stockholders Equity",
            "Total Equity Gross Minority Interest",
        ),
    )


def yahoo_statement_shares(symbol: str) -> pd.Series:
    """Ordinary shares from the statement, dated after the same filing lag."""
    return _yahoo_statement_row(symbol, ("Ordinary Shares Number", "Share Issued"))


def statement_matches_trading_currency(symbol: str) -> bool:
    """False when Yahoo's statement currency is not the traded currency.

    A book in rupiah, yuan, or dollars cannot be divided by a price in another
    currency. The book stays missing. No exchange rate is applied.
    """
    try:
        info = yf.Ticker(symbol).get_info()
    except Exception as exc:
        print(f"{symbol} currency: {exc}")
        return False
    traded = info.get("currency")
    financial = info.get("financialCurrency")
    if not traded or not financial:
        print(f"{symbol}: trading or statement currency is missing. Book left blank.")
        return False
    if str(traded).upper() != str(financial).upper():
        print(f"{symbol}: statement {financial} differs from price {traded}. Book left blank.")
        return False
    return True


def _book_per_share(equity: pd.Series, shares: pd.Series, sessions: pd.DatetimeIndex) -> pd.Series:
    """Book per share on sessions where both figures were already known."""
    if equity.empty or shares.empty or len(sessions) == 0:
        return pd.Series(dtype=float, index=sessions)
    equity_daily = equity.reindex(equity.index.union(sessions)).sort_index().ffill().reindex(sessions)
    share_daily = shares.reindex(shares.index.union(sessions)).sort_index().ffill().reindex(sessions)
    book = equity_daily / share_daily.where(share_daily > 0)
    return book.replace([np.inf, -np.inf], np.nan)


def build_market_caps(
    shares: pd.DataFrame,
    valuation_prices: pd.DataFrame,
) -> pd.DataFrame:
    """Market cap on each session from shares already known and that close."""
    columns = valuation_prices.columns.intersection(shares.columns)
    caps = pd.DataFrame(index=valuation_prices.index, columns=valuation_prices.columns, dtype=float)
    for symbol in columns:
        known = shares[symbol].dropna()
        if known.empty:
            continue
        daily = known.reindex(known.index.union(valuation_prices.index)).sort_index().ffill()
        daily = daily.reindex(valuation_prices.index)
        caps[symbol] = daily * valuation_prices[symbol]
    caps.index.name = "Date"
    return caps


def rebuild_us_fundamentals(
    symbols: list[str],
    start_date: str,
    valuation_prices: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """SEC equity and a share history that covers the US test window."""
    tickers = sec_ticker_map()
    start = pd.Timestamp(start_date)
    sessions = valuation_prices.index
    book = pd.DataFrame(index=sessions, columns=symbols, dtype=float)
    shares = pd.DataFrame(index=sessions, columns=symbols, dtype=float)
    missing_equity = []
    for symbol in symbols:
        cik = tickers.get(symbol.upper().replace(".", "-"))
        equity = pd.Series(dtype=float)
        sec_share_series = pd.Series(dtype=float)
        weighted_shares = pd.Series(dtype=float)
        if cik is None:
            missing_equity.append(symbol)
        else:
            try:
                company = load_sec_company(cik)
                equity = sec_equity(company)
                sec_share_series = sec_shares(company)
                weighted_shares = sec_weighted_shares(company)
                predecessor = PREDECESSOR_CIK.get(cik)
                if predecessor and (equity.empty or equity.index.min() > start + pd.Timedelta(days=45)):
                    earlier = sec_equity(load_sec_company(predecessor))
                    equity = splice_before(equity, earlier)
                    if sec_share_series.empty or sec_share_series.index.min() > start + pd.Timedelta(days=45):
                        sec_share_series = splice_before(sec_share_series, sec_shares(load_sec_company(predecessor)))
            except Exception as exc:
                print(f"{symbol} SEC: {exc}")
                missing_equity.append(symbol)
        splits = yahoo_splits(symbol)
        yahoo_shares = yahoo_share_history(symbol)
        chosen = choose_share_history(symbol, yahoo_shares, sec_share_series, splits, start)
        if chosen.empty or not shares_cover_window(chosen, start):
            weighted = class_b_equivalent(symbol, split_adjust_shares(weighted_shares, splits))
            chosen = splice_before(chosen, weighted)
        if not chosen.empty:
            shares[symbol] = chosen.reindex(chosen.index.union(sessions)).sort_index().ffill().reindex(sessions)
        if not equity.empty:
            book[symbol] = _book_per_share(equity, chosen, sessions)
        print(
            f"{symbol}: equity {'yes' if book[symbol].notna().any() else 'no'}, "
            f"shares {'yes' if shares[symbol].notna().any() else 'no'}",
            flush=True,
        )
    if missing_equity:
        print(f"No SEC equity for {len(missing_equity)} names: {', '.join(missing_equity[:12])}")
    caps = build_market_caps(shares, valuation_prices)
    book.index.name = "Date"
    shares.index.name = "Date"
    return book, shares, caps


def rebuild_sg_fundamentals(
    symbols: list[str],
    start_date: str,
    valuation_prices: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Yahoo book and shares for Singapore. Missing years stay missing."""
    start = pd.Timestamp(start_date)
    sessions = valuation_prices.index
    book = pd.DataFrame(index=sessions, columns=symbols, dtype=float)
    shares = pd.DataFrame(index=sessions, columns=symbols, dtype=float)
    for symbol in symbols:
        equity = _yahoo_statement_equity(symbol) if statement_matches_trading_currency(symbol) else pd.Series(dtype=float)
        splits = yahoo_splits(symbol)
        yahoo_shares = split_adjust_shares(yahoo_share_history(symbol), splits)
        statement_shares = split_adjust_shares(yahoo_statement_shares(symbol), splits)
        # Yahoo's daily share history can start years after the statement.
        # The statement count is used only before that daily history starts.
        chosen_shares = splice_before(yahoo_shares, statement_shares)
        if not chosen_shares.empty:
            shares[symbol] = (
                chosen_shares.reindex(chosen_shares.index.union(sessions)).sort_index().ffill().reindex(sessions)
            )
        if not equity.empty and not chosen_shares.empty:
            # Equity and the split-adjusted share count have to describe the
            # same claim. If both share sources start after the statement, the
            # earlier book stays missing.
            book[symbol] = _book_per_share(equity, chosen_shares, sessions)
        print(
            f"{symbol}: book {'yes' if book[symbol].notna().any() else 'no'}, "
            f"shares {'yes' if shares[symbol].notna().any() else 'no'}",
            flush=True,
        )
    caps = build_market_caps(shares, valuation_prices)
    book.index.name = "Date"
    shares.index.name = "Date"
    _ = start
    return book, shares, caps


def write_book_meta(path: Path, market: str) -> None:
    payload = {
        "market": market,
        "dated_by": "availability",
        "us_equity": (
            "SEC company facts, usable the day after the filing date. "
            "Parent equity is kept while that tag is filed. Equity including "
            "noncontrolling interest fills only before the parent tag starts or "
            "after it stops. A predecessor CIK is used only before the current filer starts."
        ),
        "shares": (
            "Yahoo share history, split-adjusted to the valuation close, never filled backward. "
            "A filed basic weighted-average count is used only before that history starts. "
            "Singapore statement shares are used only before the Yahoo share history starts."
        ),
        "singapore_book": (
            "Yahoo statements after a filing lag, only where Yahoo returned the statement "
            "and the statement currency matches the traded currency. No exchange rate is applied."
        ),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def book_already_available(raw_dir: Path) -> bool:
    meta = raw_dir / "book_meta.json"
    if not meta.exists():
        return False
    payload = json.loads(meta.read_text(encoding="utf-8"))
    return payload.get("dated_by") == "availability"
