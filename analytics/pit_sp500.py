"""Point-in-time S&P 500 backtest of one name per sector.

The universe is the index membership on each session, including companies
that later left the index. Prices for names Yahoo no longer serves come from
a public S&P 500 history that keeps those names. Book equity is the SEC
figure available the day after filing. Live settings in config.py are not
changed.

A name is scored only on sessions when it was an index member and had a
price. Sector averages and sector weights use that same day's members.
"""

from __future__ import annotations

import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analytics.performance import sharpe_ratio
from backtest.engine import BacktestEngine
from factors import sector_mean
from factors.dividend import DividendFactor
from factors.point_in_time import (
    PREDECESSOR_CIK,
    SEC_PAUSE_SECONDS,
    SEC_USER_AGENT,
    class_b_equivalent,
    load_sec_company,
    sec_equity,
    sec_shares,
    sec_ticker_map,
    sec_weighted_shares,
    split_adjust_shares,
    splice_before,
)
from factors.value import ValueFactor
from strategy.factor_strategy import (
    combine_final_score,
    hide_unlisted,
    normalize_factors,
    select_sector_best_weights,
)

CACHE = Path("/tmp/sp500-pit")
START = pd.Timestamp("2017-01-03")
TRAIN_END = pd.Timestamp("2023-01-01")
VALUE_WEIGHT = 0.2
DIVIDEND_WEIGHT = 0.8
DATA_RELEASE = "https://github.com/Johnbrick123/sp500-data/releases/download/data"
MEMBERSHIP_URL = (
    "https://raw.githubusercontent.com/fja05680/sp500/master/inputs/sp500_changes.csv"
)
CIK_LOOKUP_URL = "https://www.sec.gov/Archives/edgar/cik-lookup-data.txt"

# Tickers whose change-file name does not match the SEC legal name.
# Each CIK was checked for equity filings during that ticker's membership.
KNOWN_CIK = {
    "AABA": "0001011006",  # Altaba, formerly Yahoo
    "AIRC": "0001820877",
    "BCR": "0000009892",
    "CA": "0000356028",
    "WYND": "0001361658",  # Wyndham Worldwide, later Travel + Leisure
}

# SEC SIC ranges mapped onto the sector names already used by the live book.
# Used only when Yahoo no longer publishes a sector for the company.
SIC_SECTORS = (
    (100, 999, "Basic Materials"),
    (1000, 1299, "Basic Materials"),
    (1300, 1399, "Energy"),
    (1400, 1499, "Basic Materials"),
    (1500, 1799, "Industrials"),
    (2000, 2199, "Consumer Defensive"),
    (2200, 2399, "Consumer Cyclical"),
    (2400, 2499, "Basic Materials"),
    (2500, 2599, "Consumer Cyclical"),
    (2600, 2699, "Basic Materials"),
    (2700, 2799, "Communication Services"),
    (2800, 2829, "Basic Materials"),
    (2830, 2836, "Healthcare"),
    (2840, 2899, "Basic Materials"),
    (2900, 2999, "Energy"),
    (3000, 3299, "Industrials"),
    (3300, 3399, "Basic Materials"),
    (3400, 3569, "Industrials"),
    (3570, 3579, "Technology"),
    (3580, 3599, "Industrials"),
    (3600, 3629, "Industrials"),
    (3630, 3639, "Consumer Cyclical"),
    (3640, 3659, "Technology"),
    (3660, 3699, "Technology"),
    (3700, 3716, "Consumer Cyclical"),
    (3720, 3799, "Industrials"),
    (3800, 3829, "Technology"),
    (3840, 3859, "Healthcare"),
    (3860, 3879, "Consumer Cyclical"),
    (3900, 3999, "Consumer Cyclical"),
    (4000, 4799, "Industrials"),
    (4800, 4899, "Communication Services"),
    (4900, 4999, "Utilities"),
    (5000, 5199, "Industrials"),
    (5200, 5399, "Consumer Cyclical"),
    (5400, 5499, "Consumer Defensive"),
    (5500, 5999, "Consumer Cyclical"),
    (6000, 6499, "Financial Services"),
    (6500, 6599, "Real Estate"),
    (6600, 6797, "Financial Services"),
    (6798, 6798, "Real Estate"),
    (6799, 6799, "Financial Services"),
    (7000, 7299, "Consumer Cyclical"),
    (7300, 7369, "Industrials"),
    (7370, 7379, "Technology"),
    (7380, 7699, "Industrials"),
    (7800, 7999, "Communication Services"),
    (8000, 8099, "Healthcare"),
    (8200, 8299, "Consumer Defensive"),
    (8300, 8399, "Healthcare"),
    (8700, 8799, "Industrials"),
)


def base_ticker(ticker: str) -> str:
    """Drop the dataset suffix used for a company that later disappeared."""
    text = str(ticker).strip().upper().replace(".", "-")
    if "-" in text:
        stem, suffix = text.rsplit("-", 1)
        if len(suffix) == 6 and suffix.isdigit():
            return stem
    return text


def normalize_name(name: str) -> str:
    text = str(name).upper()
    text = re.sub(r"/[A-Z]{2}/", " ", text)
    text = text.replace("&", " AND ")
    text = re.sub(r"[^A-Z0-9 ]+", " ", text)
    text = re.sub(
        r"\b(INC|CORP|CORPORATION|CO|COMPANY|LTD|PLC|THE|CLASS|COM|NEW|GROUP|HOLDINGS|HOLDING)\b",
        " ",
        text,
    )
    return re.sub(r"\s+", " ", text).strip()


def sector_from_sic(sic) -> str | None:
    try:
        code = int(sic)
    except (TypeError, ValueError):
        return None
    for low, high, sector in SIC_SECTORS:
        if low <= code <= high:
            return sector
    return None


def membership_mask(snapshots: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """True on a session when the latest membership snapshot still lists the name.

    ``snapshots`` has columns date and ticker, one row per member on each
    change date. A session uses the last snapshot on or before that session.
    """
    frame = snapshots.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["ticker"] = frame["ticker"].astype(str)
    change_dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    tickers = sorted(frame["ticker"].unique())
    mask = pd.DataFrame(False, index=sessions, columns=tickers)
    grouped = {stamp: set(part["ticker"]) for stamp, part in frame.groupby("date")}
    for session in sessions:
        eligible = change_dates[change_dates <= session]
        if len(eligible) == 0:
            continue
        names = grouped[eligible[-1]]
        present = [name for name in names if name in mask.columns]
        mask.loc[session, present] = True
    return mask


def drop_share_outliers(shares: pd.Series, multiple: float = 8.0) -> pd.Series:
    """Drop a filed share count that is far from the company's own median.

    Some SEC share facts are off by 1,000 or 1,000,000. Split adjustment
    cannot repair that. A real split is already applied before this check.
    """
    clean = pd.to_numeric(shares, errors="coerce").dropna()
    clean = clean[clean > 0]
    if len(clean) < 3:
        return clean
    median = float(clean.median())
    if median <= 0:
        return clean
    kept = clean[(clean <= median * multiple) & (clean >= median / multiple)]
    return kept


def real_splits(splits: pd.Series) -> pd.Series:
    """Keep split ratios. A stored 0 or 1 means no split that day."""
    values = pd.to_numeric(splits, errors="coerce").dropna()
    values = values[(values > 0) & ((values - 1.0).abs() > 1e-9)]
    return values.sort_index()


def total_return_index(close: pd.Series, dividends: pd.Series) -> pd.Series:
    """Price path that reinvests each cash dividend on its ex-date."""
    close = pd.to_numeric(close, errors="coerce")
    dividends = pd.to_numeric(dividends, errors="coerce").reindex(close.index).fillna(0.0)
    growth = (close + dividends) / close.shift(1)
    growth.iloc[0] = 1.0
    growth = growth.where(close.notna() & close.shift(1).notna(), np.nan)
    growth.iloc[0] = 1.0 if pd.notna(close.iloc[0]) else np.nan
    index = growth.cumprod()
    first = close.first_valid_index()
    if first is None:
        return pd.Series(np.nan, index=close.index)
    scale = float(close.loc[first])
    out = index * scale
    out[close.isna()] = np.nan
    return out


def apply_exit_prices(
    prices: pd.DataFrame,
    exit_gaps: pd.DataFrame,
    sessions: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Put the next trade on the session after membership ends.

    A holder could not sell the last carried close. The next session is the
    fill session, so that session carries the next real trade.
    """
    out = prices.copy()
    if exit_gaps.empty:
        return out
    gaps = exit_gaps.copy()
    gaps["last_member_day"] = pd.to_datetime(gaps["last_member_day"])
    for row in gaps.itertuples(index=False):
        ticker = str(row.ticker)
        if ticker not in out.columns:
            continue
        later = sessions[sessions > pd.Timestamp(row.last_member_day)]
        if len(later) == 0 or pd.isna(row.next_close):
            continue
        fill_day = later[0]
        out.loc[fill_day, ticker] = float(row.next_close)
    return out


def _download(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        return
    request = urllib.request.Request(url, headers={"User-Agent": SEC_USER_AGENT})
    with urllib.request.urlopen(request, timeout=180) as response:
        path.write_bytes(response.read())


def ensure_source_files() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    for name in (
        "prices.parquet",
        "members.parquet",
        "exit_gaps.csv",
        "no_trade_days.csv",
        "renames.csv",
    ):
        _download(f"{DATA_RELEASE}/{name}", CACHE / name)
    _download(MEMBERSHIP_URL, CACHE / "sp500_changes.csv")
    _download(CIK_LOOKUP_URL, CACHE / "cik-lookup-data.txt")


def load_prices() -> pd.DataFrame:
    prices = pd.read_parquet(CACHE / "prices.parquet")
    prices["date"] = pd.to_datetime(prices["date"])
    prices["ticker"] = prices["ticker"].astype(str)
    return prices


def session_index(prices: pd.DataFrame) -> pd.DatetimeIndex:
    spy = prices.loc[prices["ticker"] == "SPY", "date"]
    sessions = pd.DatetimeIndex(sorted(spy.unique()))
    sessions = sessions[(sessions >= START) & (sessions <= prices["date"].max())]
    return sessions


def yahoo_history(tickers: list[str], start: str, end: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Adjusted closes, split-adjusted closes, and cash dividends from Yahoo."""
    adjusted = {}
    valuation = {}
    dividends = {}
    batch = 40
    for offset in range(0, len(tickers), batch):
        group = tickers[offset : offset + batch]
        print(f"Yahoo prices {offset + 1}-{offset + len(group)} of {len(tickers)}", flush=True)
        try:
            raw = yf.download(
                group,
                start=start,
                end=end,
                auto_adjust=False,
                actions=True,
                progress=False,
                threads=True,
            )
        except Exception as exc:
            print(f"Yahoo batch failed: {exc}")
            continue
        if raw is None or raw.empty:
            continue
        for ticker in group:
            close = _yahoo_column(raw, "Close", ticker)
            adj = _yahoo_column(raw, "Adj Close", ticker)
            div = _yahoo_column(raw, "Dividends", ticker)
            if close is None or close.dropna().empty:
                continue
            valuation[ticker] = close
            if adj is not None and adj.dropna().shape[0] >= close.dropna().shape[0] * 0.9:
                adjusted[ticker] = adj
            if div is not None:
                paid = div[div > 0]
                if not paid.empty:
                    dividends[ticker] = paid
    return (
        pd.DataFrame(adjusted),
        pd.DataFrame(valuation),
        pd.DataFrame(dividends),
    )


def _yahoo_column(raw: pd.DataFrame, field: str, ticker: str) -> pd.Series | None:
    if isinstance(raw.columns, pd.MultiIndex):
        if (field, ticker) not in raw.columns:
            return None
        series = raw[(field, ticker)]
    else:
        if field not in raw.columns:
            return None
        series = raw[field]
    series = pd.to_numeric(series, errors="coerce")
    series.index = pd.DatetimeIndex(pd.to_datetime(series.index)).tz_localize(None).normalize()
    return series


def dataset_panel(prices: pd.DataFrame, tickers: list[str], sessions: pd.DatetimeIndex, field: str) -> pd.DataFrame:
    part = prices[prices["ticker"].isin(tickers) & prices["date"].isin(sessions)]
    wide = part.pivot(index="date", columns="ticker", values=field)
    return wide.reindex(index=sessions, columns=tickers)


def choose_price_panels(
    dataset_close: pd.DataFrame,
    dataset_dividends: pd.DataFrame,
    yahoo_adj: pd.DataFrame,
    yahoo_close: pd.DataFrame,
    yahoo_dividends: pd.DataFrame,
    membership: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Yahoo history when it covers the name's membership. Otherwise the kept history."""
    tickers = list(dataset_close.columns)
    returns = pd.DataFrame(index=dataset_close.index, columns=tickers, dtype=float)
    valuation = pd.DataFrame(index=dataset_close.index, columns=tickers, dtype=float)
    dividends = pd.DataFrame(index=dataset_close.index, columns=tickers, dtype=float)
    used_yahoo = []
    used_dataset = []
    for ticker in tickers:
        member_days = membership[ticker] if ticker in membership.columns else pd.Series(False, index=membership.index)
        needed = dataset_close.index[member_days.reindex(dataset_close.index).fillna(False)]
        yahoo_ok = False
        if ticker in yahoo_close.columns and len(needed):
            covered = yahoo_close[ticker].reindex(needed)
            yahoo_ok = bool(covered.notna().mean() >= 0.98)
        if yahoo_ok:
            valuation[ticker] = yahoo_close[ticker].reindex(dataset_close.index)
            if ticker in yahoo_adj.columns:
                returns[ticker] = yahoo_adj[ticker].reindex(dataset_close.index)
            else:
                paid = (
                    yahoo_dividends[ticker].reindex(dataset_close.index).fillna(0.0)
                    if ticker in yahoo_dividends.columns
                    else pd.Series(0.0, index=dataset_close.index)
                )
                returns[ticker] = total_return_index(valuation[ticker], paid)
            if ticker in yahoo_dividends.columns:
                dividends[ticker] = yahoo_dividends[ticker].reindex(dataset_close.index)
            used_yahoo.append(ticker)
        else:
            valuation[ticker] = dataset_close[ticker]
            paid = dataset_dividends[ticker].fillna(0.0)
            returns[ticker] = total_return_index(dataset_close[ticker], paid)
            dividends[ticker] = dataset_dividends[ticker]
            used_dataset.append(ticker)
    note = {
        "yahoo_names": len(used_yahoo),
        "kept_history_names": len(used_dataset),
        "kept_history": used_dataset,
    }
    return returns, valuation, dividends, note


def load_cik_lookup() -> dict[str, list[str]]:
    mapping: dict[str, list[str]] = {}
    for line in (CACHE / "cik-lookup-data.txt").read_text(encoding="latin-1").splitlines():
        if ":" not in line:
            continue
        name, cik, *_rest = line.split(":")
        key = normalize_name(name)
        if not key or not cik.isdigit():
            continue
        mapping.setdefault(key, []).append(cik.zfill(10))
    return mapping


def ciks_for_company(company: str, lookup: dict[str, list[str]]) -> list[str]:
    """CIKs whose SEC name is the company name, or that name plus a short suffix."""
    key = normalize_name(company)
    if not key:
        return []
    found = list(lookup.get(key, []))
    for name, ciks in lookup.items():
        if name.startswith(key + " ") and len(name) - len(key) <= 24:
            found.extend(ciks)
    unique = []
    for cik in found:
        if cik not in unique:
            unique.append(cik)
    return unique


def company_names() -> dict[str, list[str]]:
    """Every company name the membership-change file records for a ticker."""
    changes = pd.read_csv(CACHE / "sp500_changes.csv")
    names: dict[str, list[str]] = {}
    for row in changes.itertuples(index=False):
        ticker = base_ticker(row.ticker)
        if isinstance(row.company, str) and row.company.strip():
            bucket = names.setdefault(ticker, [])
            if row.company.strip() not in bucket:
                bucket.append(row.company.strip())
    return names


def sec_submissions(cik: str) -> dict:
    path = CACHE / "sec" / f"submissions-{cik}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    time.sleep(SEC_PAUSE_SECONDS)
    request = urllib.request.Request(
        f"https://data.sec.gov/submissions/CIK{cik}.json",
        headers={"User-Agent": SEC_USER_AGENT},
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        payload = json.loads(response.read().decode())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def submissions_tickers(payload: dict) -> set[str]:
    found = {base_ticker(item) for item in payload.get("tickers") or []}
    return found


def resolve_cik(
    ticker: str,
    current_map: dict[str, str],
    names: dict[str, str],
    lookup: dict[str, list[str]],
) -> tuple[str | None, dict | None]:
    base = base_ticker(ticker)
    candidates = []
    if base in KNOWN_CIK:
        candidates.append(KNOWN_CIK[base])
    if base in current_map:
        candidates.append(current_map[base])
    company_list = names.get(base) or []
    for company in company_list:
        candidates.extend(ciks_for_company(company, lookup))
    seen = []
    for cik in candidates:
        if cik not in seen:
            seen.append(cik)
    named = []
    current_cik = current_map.get(base)
    for cik in seen:
        try:
            payload = sec_submissions(cik)
        except Exception as exc:
            print(f"{ticker} submissions {cik}: {exc}")
            continue
        tickers = submissions_tickers(payload)
        # A dead symbol can be reused. Trust a ticker hit only for the
        # company the SEC ticker file still lists.
        if cik == current_cik and (base in tickers or not tickers):
            return cik, payload
        if cik == KNOWN_CIK.get(base):
            return cik, payload
        ticker_hit = base in tickers
        if any(_name_matches(company, payload, allow_short=ticker_hit) for company in company_list):
            named.append((cik, payload))
    if not named:
        return None, None
    key = normalize_name(company_list[-1]) if company_list else ""
    exact = [
        item for item in named
        if normalize_name(item[1].get("name", "")) == key
        or key in {normalize_name(row.get("name", "")) for row in item[1].get("formerNames") or []}
    ]
    pool = exact or named
    with_sic = [item for item in pool if item[1].get("sic")]
    pool = with_sic or pool
    if len(pool) == 1:
        return pool[0]
    return _pick_filer_with_recent_equity(pool)


def _pick_filer_with_recent_equity(candidates: list[tuple[str, dict]]) -> tuple[str | None, dict | None]:
    """Keep the filer that still reported equity during the test window."""
    best = None
    best_stamp = pd.Timestamp.min
    for cik, payload in candidates:
        try:
            equity = sec_equity(cached_companyfacts(cik))
        except Exception:
            continue
        if equity.empty:
            continue
        stamp = pd.Timestamp(equity.index.max())
        if stamp >= pd.Timestamp("2016-01-01") and stamp > best_stamp:
            best = (cik, payload)
            best_stamp = stamp
    if best is not None:
        return best
    return None, None


def _name_matches(company: str, payload: dict, allow_short: bool = False) -> bool:
    """True when the SEC name is the company, allowing a longer legal name."""
    key = normalize_name(company)
    minimum = 3 if allow_short else 4
    if len(key) < minimum:
        return False
    labels = [normalize_name(payload.get("name", ""))]
    labels.extend(normalize_name(item.get("name", "")) for item in payload.get("formerNames") or [])
    for label in labels:
        if label == key or label.startswith(key + " "):
            return True
    return False


def cached_companyfacts(cik: str) -> dict:
    path = CACHE / "sec" / f"facts-{cik}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    payload = load_sec_company(cik)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def splits_for(ticker: str, prices: pd.DataFrame) -> pd.Series:
    part = prices.loc[prices["ticker"] == ticker, ["date", "stock_splits"]].dropna()
    if part.empty:
        return pd.Series(dtype=float)
    series = pd.Series(part["stock_splits"].to_numpy(), index=pd.to_datetime(part["date"]))
    return real_splits(series)


def build_fundamentals(
    tickers: list[str],
    valuation: pd.DataFrame,
    prices: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, dict]]:
    current_map = sec_ticker_map()
    names = company_names()
    lookup = load_cik_lookup()
    sessions = valuation.index
    book = pd.DataFrame(index=sessions, columns=tickers, dtype=float)
    shares = pd.DataFrame(index=sessions, columns=tickers, dtype=float)
    meta = {}
    missing = []
    for i, ticker in enumerate(tickers, start=1):
        cik, submission = resolve_cik(ticker, current_map, names, lookup)
        sic = None if submission is None else submission.get("sic")
        meta[ticker] = {
            "cik": cik,
            "sic": sic,
            "sic_sector": sector_from_sic(sic),
            "sec_name": None if submission is None else submission.get("name"),
        }
        if cik is None:
            missing.append(ticker)
            print(f"{ticker}: no SEC match", flush=True)
            continue
        try:
            company = cached_companyfacts(cik)
            equity = sec_equity(company)
            share_series = sec_shares(company)
            weighted = sec_weighted_shares(company)
            predecessor = PREDECESSOR_CIK.get(cik)
            start = sessions[0]
            if predecessor and (equity.empty or equity.index.min() > start + pd.Timedelta(days=45)):
                earlier = sec_equity(cached_companyfacts(predecessor))
                equity = splice_before(equity, earlier)
                if share_series.empty or share_series.index.min() > start + pd.Timedelta(days=45):
                    share_series = splice_before(share_series, sec_shares(cached_companyfacts(predecessor)))
        except Exception as exc:
            print(f"{ticker} SEC facts: {exc}", flush=True)
            missing.append(ticker)
            continue
        splits = splits_for(ticker, prices)
        chosen = class_b_equivalent(base_ticker(ticker), split_adjust_shares(share_series, splits))
        chosen = drop_share_outliers(chosen)
        if chosen.empty or chosen.index.min() > sessions[0] + pd.Timedelta(days=45):
            fallback = class_b_equivalent(base_ticker(ticker), split_adjust_shares(weighted, splits))
            fallback = drop_share_outliers(fallback)
            chosen = splice_before(chosen, fallback)
            chosen = drop_share_outliers(chosen)
        if not chosen.empty:
            shares[ticker] = chosen.reindex(chosen.index.union(sessions)).sort_index().ffill().reindex(sessions)
        if not equity.empty and not chosen.empty:
            equity_daily = equity.reindex(equity.index.union(sessions)).sort_index().ffill().reindex(sessions)
            share_daily = shares[ticker]
            book[ticker] = (equity_daily / share_daily.where(share_daily > 0)).replace([np.inf, -np.inf], np.nan)
        if i % 25 == 0 or i == len(tickers):
            print(f"SEC {i}/{len(tickers)}", flush=True)
    caps = shares * valuation
    print(f"SEC matches missing for {len(missing)} names")
    return book, shares, caps, meta


def yahoo_sectors(tickers: list[str]) -> dict[str, str]:
    path = CACHE / "yahoo_sectors.json"
    cached = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for ticker in tickers:
        if ticker in cached:
            continue
        sector = None
        try:
            info = yf.Ticker(ticker).info or {}
            sector = info.get("sector")
        except Exception:
            sector = None
        cached[ticker] = sector
        if len(cached) % 25 == 0:
            path.write_text(json.dumps(cached), encoding="utf-8")
            print(f"Yahoo sectors {len(cached)}", flush=True)
    path.write_text(json.dumps(cached), encoding="utf-8")
    return {ticker: sector for ticker, sector in cached.items() if sector}


def build_categorizations(tickers: list[str], meta: dict[str, dict]) -> pd.DataFrame:
    yahoo = yahoo_sectors(tickers)
    rows = {}
    for ticker in tickers:
        sector = yahoo.get(ticker) or meta.get(ticker, {}).get("sic_sector") or "Unknown"
        rows[ticker] = {"sector": sector, "market_cap": np.nan}
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "Ticker"
    return frame


def sector_frame(mean_df: pd.DataFrame, std_df: pd.DataFrame) -> pd.DataFrame:
    return pd.concat(
        {f"{sector}_mean": mean_df[sector] for sector in mean_df.columns}
        | {f"{sector}_std": std_df[sector] for sector in std_df.columns},
        axis=1,
    )


def mask_to_members(frame: pd.DataFrame, membership: pd.DataFrame) -> pd.DataFrame:
    aligned = membership.reindex(index=frame.index, columns=frame.columns).fillna(False)
    return frame.where(aligned)


def yearly_returns(equity: pd.Series) -> dict[str, float]:
    equity = equity.dropna()
    out = {}
    years = sorted(set(equity.index.year))
    for year in years:
        part = equity[equity.index.year == year]
        prior = equity[equity.index.year < year]
        start_value = float(prior.iloc[-1]) if len(prior) else float(part.iloc[0])
        # The first session is the starting capital, before any fill.
        if not len(prior):
            start_value = float(part.iloc[0])
        out[str(year)] = float(part.iloc[-1] / start_value - 1.0)
    return out


def regime_returns(strategy: pd.Series, spy_close: pd.Series) -> dict[str, float]:
    """Bull when the prior SPY close is above its prior 200-session average."""
    close = spy_close.sort_index()
    average = close.rolling(200).mean()
    bull = (close.shift(1) > average.shift(1)).reindex(strategy.index)
    out = {}
    for label, flag in (("bull", True), ("bear", False)):
        rets = strategy[bull == flag].dropna()
        out[f"{label}_days"] = int(len(rets))
        out[f"{label}_return"] = float((1.0 + rets).prod() - 1.0) if len(rets) else None
    return out


def run() -> dict:
    (ROOT / "data" / "us" / "pit").mkdir(parents=True, exist_ok=True)
    print("Loading point-in-time source files", flush=True)
    ensure_source_files()
    prices = load_prices()
    print(f"Loaded {len(prices)} price rows", flush=True)
    sessions = session_index(prices)
    members = pd.read_parquet(CACHE / "members.parquet")
    membership = membership_mask(members, sessions)
    # Keep names that were members at least once in the window, and that have a price.
    window_members = membership.loc[membership.index >= START]
    tickers = [ticker for ticker in window_members.columns if bool(window_members[ticker].any())]
    priced = set(prices["ticker"].unique())
    tickers = [ticker for ticker in tickers if ticker in priced]
    membership = membership.reindex(columns=tickers).fillna(False)

    end = (sessions.max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    yahoo_adj, yahoo_close, yahoo_div = yahoo_history(tickers, START.strftime("%Y-%m-%d"), end)
    dataset_close = dataset_panel(prices, tickers, sessions, "close")
    dataset_div = dataset_panel(prices, tickers, sessions, "dividends")
    # A zero means no payment that day. The dividend factor carries the last
    # payment forward, so a zero must stay blank rather than replace it.
    dataset_div = dataset_div.where(dataset_div > 0)
    returns, valuation, dividends, price_note = choose_price_panels(
        dataset_close,
        dataset_div,
        yahoo_adj,
        yahoo_close,
        yahoo_div,
        membership,
    )

    no_trade = pd.read_csv(CACHE / "no_trade_days.csv", parse_dates=["date"])
    for row in no_trade.itertuples(index=False):
        if row.ticker in valuation.columns and row.date in valuation.index:
            valuation.loc[row.date, row.ticker] = np.nan
            returns.loc[row.date, row.ticker] = np.nan

    exit_gaps = pd.read_csv(CACHE / "exit_gaps.csv")
    returns = apply_exit_prices(returns, exit_gaps, sessions)
    valuation = apply_exit_prices(valuation, exit_gaps, sessions)

    book, shares, caps, meta = build_fundamentals(tickers, valuation, prices)
    categorizations = build_categorizations(tickers, meta)
    known = categorizations["sector"] != "Unknown"
    categorizations = categorizations.loc[known]
    tickers = [ticker for ticker in tickers if ticker in categorizations.index]
    returns = returns[tickers]
    valuation = valuation[tickers]
    dividends = dividends[tickers]
    book = book[tickers]
    caps = caps[tickers]
    membership = membership[tickers]

    value = ValueFactor(valuation, book, already_available=True).calculate_value_factor()
    dividend = DividendFactor(valuation, dividends).calculate_dividend_factor()
    value = mask_to_members(value, membership)
    dividend = mask_to_members(dividend, membership)
    caps = mask_to_members(caps, membership)

    factors = pd.concat(
        [dividend.add_suffix("_dividend"), value.add_suffix("_value")],
        axis=1,
    )
    sector_value = sector_frame(*sector_mean(value, categorizations))
    sector_dividend = sector_frame(*sector_mean(dividend, categorizations))
    empty = pd.DataFrame(index=valuation.index)
    normalized, scored = normalize_factors(
        factors,
        categorizations,
        sector_value,
        sector_dividend,
        empty,
        empty,
    )
    score = combine_final_score(
        normalized,
        scored,
        momentum_weightage=0.0,
        value_weightage=VALUE_WEIGHT,
        volatility_weightage=0.0,
        dividend_weightage=DIVIDEND_WEIGHT,
    )
    score = hide_unlisted(score, returns)
    score = mask_to_members(score, membership)
    weights = select_sector_best_weights(
        score,
        categorizations,
        max_sector_weight=1.0,
        top_n_per_sector=1,
        market_caps=caps,
    )
    backtest = BacktestEngine(returns, weights, initial_capital=100_000.0, market="us").run()

    spy_close = dataset_panel(prices, ["SPY"], sessions, "close")["SPY"]
    spy_div = dataset_panel(prices, ["SPY"], sessions, "dividends")["SPY"].fillna(0.0)
    spy_adj = yahoo_history(["SPY"], START.strftime("%Y-%m-%d"), end)[0]
    if "SPY" in spy_adj.columns and spy_adj["SPY"].notna().mean() > 0.98:
        spy_prices = spy_adj["SPY"].reindex(sessions)
    else:
        spy_prices = total_return_index(spy_close, spy_div)
    spy_returns = spy_prices.pct_change()
    spy_equity = 100_000.0 * (1.0 + spy_returns.fillna(0.0)).cumprod()
    spy_equity.iloc[0] = 100_000.0

    held = weights.columns[(weights > 0).any()]
    later_left = []
    last_member = membership.apply(lambda col: col[col].index.max() if col.any() else pd.NaT)
    for ticker in held:
        left = last_member.get(ticker)
        if pd.notna(left) and left < sessions.max():
            later_left.append(ticker)

    member_days = int(membership.loc[START:].to_numpy().sum())
    priced_member_days = int((membership.loc[START:] & returns.loc[START:].notna()).to_numpy().sum())
    book_member_days = int((membership.loc[START:] & book.reindex_like(membership).loc[START:].notna()).to_numpy().sum())

    strategy_years = yearly_returns(backtest["equity"])
    spy_years = yearly_returns(spy_equity)
    years = []
    for year in strategy_years:
        years.append(
            {
                "year": int(year),
                "strategy": strategy_years[year],
                "spy": spy_years.get(year),
                "ahead": strategy_years[year] > spy_years.get(year, np.nan),
            }
        )

    holdout = backtest[backtest.index >= TRAIN_END]
    spy_holdout = spy_equity[spy_equity.index >= TRAIN_END]
    result = {
        "rule": "One name per sector. Score is 20% value and 80% dividend. Universe is that session's S&P 500 members.",
        "start": str(backtest.index[0].date()),
        "end": str(backtest.index[-1].date()),
        "strategy_return": float(backtest["equity"].iloc[-1] / backtest["equity"].iloc[0] - 1.0),
        "spy_return": float(spy_equity.iloc[-1] / spy_equity.iloc[0] - 1.0),
        "strategy_sharpe": sharpe_ratio(backtest["return"]),
        "years_ahead": int(sum(1 for row in years if row["ahead"])),
        "years": years,
        "holdout_strategy": float(holdout["equity"].iloc[-1] / holdout["equity"].iloc[0] - 1.0),
        "holdout_spy": float(spy_holdout.iloc[-1] / spy_holdout.iloc[0] - 1.0),
        "regime": regime_returns(backtest["return"], spy_close),
        "spy_regime": regime_returns(spy_returns, spy_close),
        "member_days": member_days,
        "priced_member_days": priced_member_days,
        "book_member_days": book_member_days,
        "names": len(tickers),
        "names_held": int(len(held)),
        "held_names_that_later_left": later_left,
        "price_sources": price_note,
        "unknown_sector_dropped": int((~known).sum()) if hasattr(known, "sum") else None,
        "live_config_changed": False,
    }
    out = ROOT / "data" / "us" / "processed" / "pit_sp500.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    weights.to_csv(ROOT / "data" / "us" / "pit" / "weights.csv")
    backtest.to_csv(ROOT / "data" / "us" / "pit" / "backtest.csv")
    print(json.dumps({k: result[k] for k in result if k != "price_sources"}, indent=2))
    print("kept history names", price_note["kept_history_names"])
    return result


if __name__ == "__main__":
    (ROOT / "data" / "us" / "pit").mkdir(parents=True, exist_ok=True)
    run()
