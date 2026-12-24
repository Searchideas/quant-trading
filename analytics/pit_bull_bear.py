"""Point-in-time S&P 500 search for the bull and bear factor mix.

The universe is each session's index members, including companies that later
left. A bull session is one where SPY's prior close is above its prior
200-session average. At the start of each year the bull mix, the bear mix,
and the number of names per sector are chosen from earlier sessions only.
That year's sessions are then traded with the frozen choice. Live settings
in config.py are not changed.
"""

from __future__ import annotations

import json
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analytics.bull_bear import LIVE_MIX, bull_labels
from analytics.fast_engine import engine_returns
from analytics.leaf_weight_search import grid
from analytics.performance import sharpe_ratio
from analytics.pit_sp500 import (
    CACHE,
    START,
    TRAIN_END,
    apply_exit_prices,
    build_categorizations,
    build_fundamentals,
    choose_price_panels,
    dataset_panel,
    ensure_source_files,
    load_prices,
    mask_to_members,
    membership_mask,
    sector_frame,
    session_index,
    total_return_index,
    yahoo_history,
    yearly_returns,
)
from factors import sector_mean
from factors.dividend import DividendFactor
from factors.momentum import MomentumFactor
from factors.point_in_time import local_session_prices
from factors.value import ValueFactor
from factors.volatility import VolatilityFactor
from strategy.factor_strategy import hide_unlisted, normalize_factors, select_sector_best_weights

PANEL_DIR = CACHE / "bull_bear_panels"
LIBRARY_PATH = CACHE / "bull_bear_library.parquet"
PASTED_BULL = (0.0, 0.2, 0.0, 0.8)
PASTED_BEAR = (0.0, 0.2, 0.1, 0.7)
FACTORS = ("momentum", "value", "volatility", "dividend")
MIN_DAYS = 60
WALK_START_YEAR = 2020

_STATE: dict = {}


def prepare_panels() -> dict:
    """Build or reload the point-in-time price, factor, and membership panels."""
    ready = PANEL_DIR / "ready"
    if ready.exists():
        return _load_panels()

    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading point-in-time source files", flush=True)
    ensure_source_files()
    prices = load_prices()
    sessions = session_index(prices)
    members = pd.read_parquet(CACHE / "members.parquet")
    membership = membership_mask(members, sessions)
    window_members = membership.loc[membership.index >= START]
    tickers = [ticker for ticker in window_members.columns if bool(window_members[ticker].any())]
    priced = set(prices["ticker"].unique())
    tickers = [ticker for ticker in tickers if ticker in priced]
    membership = membership.reindex(columns=tickers).fillna(False)

    end = (sessions.max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    yahoo_adj, yahoo_close, yahoo_div = yahoo_history(tickers, START.strftime("%Y-%m-%d"), end)
    dataset_close = dataset_panel(prices, tickers, sessions, "close")
    dataset_div = dataset_panel(prices, tickers, sessions, "dividends")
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

    book, _shares, caps, meta = build_fundamentals(tickers, valuation, prices)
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

    returns.to_parquet(PANEL_DIR / "returns.parquet")
    valuation.to_parquet(PANEL_DIR / "valuation.parquet")
    dividends.to_parquet(PANEL_DIR / "dividends.parquet")
    book.to_parquet(PANEL_DIR / "book.parquet")
    caps.to_parquet(PANEL_DIR / "caps.parquet")
    membership.to_parquet(PANEL_DIR / "membership.parquet")
    categorizations.to_csv(PANEL_DIR / "categorizations.csv")
    spy_close = _spy_close(prices)
    spy_close.to_csv(PANEL_DIR / "spy_close.csv")
    (PANEL_DIR / "price_note.json").write_text(json.dumps(price_note), encoding="utf-8")
    ready.write_text("ok", encoding="utf-8")
    return _load_panels()


def _spy_close(prices: pd.DataFrame) -> pd.Series:
    spy = prices.loc[prices["ticker"] == "SPY", ["date", "close"]].dropna()
    close = pd.Series(spy["close"].to_numpy(), index=pd.to_datetime(spy["date"]))
    close = close[~close.index.duplicated(keep="last")].sort_index()
    close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
    return close


def _load_panels() -> dict:
    categorizations = pd.read_csv(PANEL_DIR / "categorizations.csv", index_col=0)
    spy_close = pd.read_csv(PANEL_DIR / "spy_close.csv", index_col=0, parse_dates=True).iloc[:, 0]
    spy_close.index = pd.DatetimeIndex(spy_close.index).tz_localize(None).normalize()
    return {
        "returns": pd.read_parquet(PANEL_DIR / "returns.parquet"),
        "valuation": pd.read_parquet(PANEL_DIR / "valuation.parquet"),
        "dividends": pd.read_parquet(PANEL_DIR / "dividends.parquet"),
        "book": pd.read_parquet(PANEL_DIR / "book.parquet"),
        "caps": pd.read_parquet(PANEL_DIR / "caps.parquet"),
        "membership": pd.read_parquet(PANEL_DIR / "membership.parquet"),
        "categorizations": categorizations,
        "spy_close": spy_close,
        "price_note": json.loads((PANEL_DIR / "price_note.json").read_text(encoding="utf-8")),
    }


def build_scores(panels: dict) -> dict:
    """Sector z-scores that use only that session's members."""
    returns = panels["returns"]
    membership = panels["membership"].reindex(index=returns.index, columns=returns.columns).fillna(False)
    categorizations = panels["categorizations"]
    tickers = list(returns.columns)
    valuation = panels["valuation"]
    value = ValueFactor(valuation, panels["book"], already_available=True).calculate_value_factor()
    dividend = DividendFactor(valuation, panels["dividends"]).calculate_dividend_factor()
    momentum = MomentumFactor(returns).calculate_momentum()
    volatility = VolatilityFactor(returns).calculate_volatility()
    raw = {
        "value": mask_to_members(value, membership),
        "dividend": mask_to_members(dividend, membership),
        "momentum": mask_to_members(momentum, membership),
        "volatility": mask_to_members(volatility, membership),
    }
    factors = pd.concat([raw[name].add_suffix(f"_{name}") for name in FACTORS], axis=1)
    sector_frames = {}
    for name in FACTORS:
        sector_frames[name] = sector_frame(*sector_mean(raw[name], categorizations))
    normalized, scored = normalize_factors(
        factors,
        categorizations,
        sector_frames["value"],
        sector_frames["dividend"],
        sector_frames["momentum"],
        sector_frames["volatility"],
    )
    parts = {}
    for name in FACTORS:
        columns = []
        missing = np.full(len(normalized), np.nan)
        for ticker in scored:
            col = f"{ticker}_{name}"
            columns.append(
                normalized[col].to_numpy(dtype=float) if col in normalized.columns else missing
            )
        parts[name] = np.column_stack(columns)
    prices = local_session_prices(returns.reindex(index=normalized.index, columns=scored))
    index = prices.index
    membership = membership.reindex(index=index, columns=scored).fillna(False)
    caps = panels["caps"].reindex(index=index, columns=scored)
    caps = mask_to_members(caps, membership)
    return {
        "index": index,
        "tickers": scored,
        "parts": {name: pd.DataFrame(parts[name], index=normalized.index, columns=scored).reindex(index).to_numpy() for name in FACTORS},
        "prices": prices,
        "caps": caps,
        "membership": membership,
        "categorizations": categorizations.reindex(scored),
        "listed": hide_unlisted(
            pd.DataFrame(1.0, index=index, columns=scored),
            prices,
        ).notna(),
    }


def score_frame(parts: dict, mix: tuple, index, tickers, membership, listed) -> pd.DataFrame:
    values = np.zeros((len(index), len(tickers)), dtype=float)
    missing = np.zeros(values.shape, dtype=bool)
    for weight, name in zip(mix, FACTORS):
        if weight == 0:
            continue
        part = parts[name]
        values = values + weight * part
        missing = missing | ~np.isfinite(part)
    values = np.where(missing, np.nan, values)
    frame = pd.DataFrame(values, index=index, columns=tickers)
    frame = frame.where(listed.reindex(index=index, columns=tickers).fillna(False))
    frame = frame.where(membership.reindex(index=index, columns=tickers).fillna(False))
    return frame


def book_returns(score: pd.DataFrame, n: int, state: dict) -> pd.Series:
    weights = select_sector_best_weights(
        score,
        state["categorizations"],
        max_sector_weight=1.0,
        top_n_per_sector=n,
        market_caps=state["caps"],
    )
    return engine_returns(state["prices"], weights)


def _init(state: dict) -> None:
    _STATE.clear()
    _STATE.update(state)


def _library_job(job: tuple) -> tuple:
    mix, n = job
    score = score_frame(
        _STATE["parts"],
        mix,
        _STATE["index"],
        _STATE["tickers"],
        _STATE["membership"],
        _STATE["listed"],
    )
    returns = book_returns(score, n, _STATE)
    return mix, n, returns


def sharpe_on(returns: pd.Series, mask: pd.Series) -> float:
    path = returns[mask.reindex(returns.index).fillna(False)].dropna()
    if len(path) < MIN_DAYS:
        return float("nan")
    return float(sharpe_ratio(path))


def choose_mix(library: dict, mask: pd.Series) -> tuple[tuple, float]:
    best_mix = LIVE_MIX
    best = float("-inf")
    for mix, returns in library.items():
        score = sharpe_on(returns, mask)
        if np.isfinite(score) and score > best:
            best = score
            best_mix = mix
    if not np.isfinite(best):
        return LIVE_MIX, float("nan")
    return best_mix, best


def stitch_score(parts, index, tickers, membership, listed, labels, bull_mix, bear_mix) -> pd.DataFrame:
    bull = score_frame(parts, bull_mix, index, tickers, membership, listed)
    bear = score_frame(parts, bear_mix, index, tickers, membership, listed)
    use_bull = labels.reindex(index).fillna(False).astype(bool)
    out = bear.copy()
    out.loc[use_bull] = bull.loc[use_bull]
    return out


def window_return(equity: pd.Series, start: pd.Timestamp | None = None) -> float:
    path = equity if start is None else equity[equity.index >= start]
    if len(path) < 2:
        return float("nan")
    return float(path.iloc[-1] / path.iloc[0] - 1.0)


def equity_from_returns(returns: pd.Series, initial: float = 100_000.0) -> pd.Series:
    equity = initial * (1.0 + returns.fillna(0.0)).cumprod()
    equity.iloc[0] = initial
    return equity


def spy_equity(panels: dict, index: pd.DatetimeIndex) -> pd.Series:
    prices = load_prices()
    sessions = index
    spy_close = dataset_panel(prices, ["SPY"], sessions, "close")["SPY"]
    spy_div = dataset_panel(prices, ["SPY"], sessions, "dividends")["SPY"].fillna(0.0)
    end = (sessions.max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    spy_adj = yahoo_history(["SPY"], START.strftime("%Y-%m-%d"), end)[0]
    if "SPY" in spy_adj.columns and spy_adj["SPY"].notna().mean() > 0.98:
        spy_prices = spy_adj["SPY"].reindex(sessions)
    else:
        spy_prices = total_return_index(spy_close, spy_div)
    spy_returns = spy_prices.pct_change()
    equity = 100_000.0 * (1.0 + spy_returns.fillna(0.0)).cumprod()
    equity.iloc[0] = 100_000.0
    return equity


def mix_label(mix: tuple) -> str:
    return " / ".join(str(int(round(weight * 100))) for weight in mix)


def prior_mask(index: pd.DatetimeIndex, year: int) -> pd.Series:
    """Sessions strictly before the year. Later returns cannot enter the choice."""
    return pd.Series(index < pd.Timestamp(year=year, month=1, day=1), index=index)


def choose_before(
    libraries: dict,
    state: dict,
    labels: pd.Series,
    earned: pd.Series,
    year: int,
) -> dict | None:
    """Pick bull mix, bear mix, and names per sector from sessions before `year`."""
    prior = prior_mask(state["index"], year)
    bull_train = prior & earned.eq(True)
    bear_train = prior & earned.eq(False)
    if int(bull_train.sum()) < MIN_DAYS or int(bear_train.sum()) < MIN_DAYS:
        return None
    best = None
    for n in range(1, 6):
        bull_mix, bull_sharpe = choose_mix(libraries[n], bull_train)
        bear_mix, bear_sharpe = choose_mix(libraries[n], bear_train)
        score = stitch_score(
            state["parts"],
            state["index"],
            state["tickers"],
            state["membership"],
            state["listed"],
            labels,
            bull_mix,
            bear_mix,
        )
        returns = book_returns(score, n, state)
        pre = returns[prior.reindex(returns.index).fillna(False)]
        row = {
            "year": year,
            "n": n,
            "bull_mix": list(bull_mix),
            "bear_mix": list(bear_mix),
            "bull_train_sharpe": bull_sharpe,
            "bear_train_sharpe": bear_sharpe,
            "prior_sharpe": float(sharpe_ratio(pre)),
            "bull_days": int(bull_train.sum()),
            "bear_days": int(bear_train.sum()),
            "score": score,
        }
        if best is None or row["prior_sharpe"] > best["prior_sharpe"]:
            best = row
    return best


def walk_forward_weights(libraries: dict, state: dict, labels: pd.Series, earned: pd.Series) -> tuple[pd.DataFrame, list]:
    """Hold each year's book only after that year's choice is known."""
    weights = pd.DataFrame(0.0, index=state["index"], columns=state["tickers"])
    choices = []
    years = sorted({int(stamp.year) for stamp in state["index"] if stamp.year >= WALK_START_YEAR})
    for year in years:
        choice = choose_before(libraries, state, labels, earned, year)
        if choice is None:
            continue
        book = select_sector_best_weights(
            choice["score"],
            state["categorizations"],
            max_sector_weight=1.0,
            top_n_per_sector=choice["n"],
            market_caps=state["caps"],
        )
        in_year = weights.index.year == year
        weights.loc[in_year] = book.loc[in_year]
        choices.append({k: v for k, v in choice.items() if k != "score"})
        print(
            f"{year}: n={choice['n']} bull {mix_label(tuple(choice['bull_mix']))} "
            f"bear {mix_label(tuple(choice['bear_mix']))} prior Sharpe {choice['prior_sharpe']:.3f}",
            flush=True,
        )
    return weights, choices


def load_library(state: dict, mixes: list) -> dict:
    if LIBRARY_PATH.exists():
        frame = pd.read_parquet(LIBRARY_PATH)
        libraries = {n: {} for n in range(1, 6)}
        for column in frame.columns:
            n_text, mix_text = column.split("|", 1)
            mix = tuple(float(part) for part in mix_text.split(","))
            libraries[int(n_text)][mix] = frame[column]
        if all(len(libraries[n]) == len(mixes) for n in range(1, 6)):
            print("Loaded saved mix library", flush=True)
            return libraries

    jobs = [(mix, n) for n in range(1, 6) for mix in mixes]
    print(f"Scoring {len(jobs)} books", flush=True)
    libraries = {n: {} for n in range(1, 6)}
    context = get_context("fork")
    done = 0
    with context.Pool(processes=4, initializer=_init, initargs=(state,)) as pool:
        for mix, n, returns in pool.imap_unordered(_library_job, jobs, chunksize=1):
            libraries[n][mix] = returns
            done += 1
            if done % 40 == 0 or done == len(jobs):
                print(f"book {done}/{len(jobs)}", flush=True)
    columns = {}
    for n, library in libraries.items():
        for mix, returns in library.items():
            columns[f"{n}|{','.join(str(weight) for weight in mix)}"] = returns
    pd.DataFrame(columns).to_parquet(LIBRARY_PATH)
    return libraries


def run() -> dict:
    panels = prepare_panels()
    state = build_scores(panels)
    labels = bull_labels(panels["spy_close"], state["index"]).astype("boolean")
    earned = labels.shift(2)
    train = pd.Series(state["index"] < TRAIN_END, index=state["index"])
    bull_train = train & earned.eq(True)
    bear_train = train & earned.eq(False)
    mixes = grid(step=10)
    if LIVE_MIX not in mixes:
        mixes.append(LIVE_MIX)

    libraries = load_library(state, mixes)

    rows = []
    chosen = None
    for n in range(1, 6):
        bull_mix, bull_sharpe = choose_mix(libraries[n], bull_train)
        bear_mix, bear_sharpe = choose_mix(libraries[n], bear_train)
        score = stitch_score(
            state["parts"],
            state["index"],
            state["tickers"],
            state["membership"],
            state["listed"],
            labels,
            bull_mix,
            bear_mix,
        )
        returns = book_returns(score, n, state)
        equity = equity_from_returns(returns)
        pre = returns[returns.index < TRAIN_END]
        row = {
            "n": n,
            "bull_mix": list(bull_mix),
            "bear_mix": list(bear_mix),
            "bull_train_sharpe": bull_sharpe,
            "bear_train_sharpe": bear_sharpe,
            "pre_sharpe": float(sharpe_ratio(pre)),
            "full": window_return(equity),
            "holdout": window_return(equity, TRAIN_END),
        }
        rows.append(row)
        if chosen is None or row["pre_sharpe"] > chosen["pre_sharpe"]:
            chosen = {**row, "returns": returns, "equity": equity}
        print(f"n={n} pre Sharpe {row['pre_sharpe']:.3f} full {row['full']:.3%}", flush=True)

    live_score = score_frame(
        state["parts"], LIVE_MIX, state["index"], state["tickers"], state["membership"], state["listed"]
    )
    live_returns = book_returns(live_score, 3, state)
    live_equity = equity_from_returns(live_returns)

    pasted_score = stitch_score(
        state["parts"],
        state["index"],
        state["tickers"],
        state["membership"],
        state["listed"],
        labels,
        PASTED_BULL,
        PASTED_BEAR,
    )
    pasted_returns = book_returns(pasted_score, 1, state)
    pasted_equity = equity_from_returns(pasted_returns)

    fixed_score = score_frame(
        state["parts"],
        (0.0, 0.2, 0.0, 0.8),
        state["index"],
        state["tickers"],
        state["membership"],
        state["listed"],
    )
    fixed_returns = book_returns(fixed_score, 1, state)
    fixed_equity = equity_from_returns(fixed_returns)

    walk_weights, walk_choices = walk_forward_weights(libraries, state, labels, earned)
    walk_returns = engine_returns(state["prices"], walk_weights)
    walk_equity = equity_from_returns(walk_returns)
    walk_start = pd.Timestamp(year=WALK_START_YEAR, month=1, day=1)

    spy = spy_equity(panels, state["index"])
    years = []
    chosen_years = yearly_returns(chosen["equity"])
    live_years = yearly_returns(live_equity)
    pasted_years = yearly_returns(pasted_equity)
    walk_years = yearly_returns(walk_equity)
    spy_years = yearly_returns(spy)
    spy_walk_years = spy_years
    for year in chosen_years:
        years.append(
            {
                "year": int(year),
                "spy": spy_years.get(year),
                "live": live_years.get(year),
                "chosen": chosen_years[year],
                "pasted_mixes": pasted_years.get(year),
                "walk_forward": walk_years.get(year) if int(year) >= WALK_START_YEAR else None,
                "spy_walk_forward": spy_walk_years.get(year) if int(year) >= WALK_START_YEAR else None,
            }
        )

    result = {
        "rule": (
            "Point-in-time S&P 500 members. Bull when the prior SPY close is above "
            "its prior 200-session average. Each year's bull mix, bear mix, and names "
            "per sector are chosen from earlier sessions only."
        ),
        "walk_forward_start": str(walk_start.date()),
        "walk_forward_return": float(
            walk_equity.iloc[-1] / walk_equity[walk_equity.index < walk_start].iloc[-1] - 1.0
        ),
        "walk_forward_spy": float(spy.iloc[-1] / spy[spy.index < walk_start].iloc[-1] - 1.0),
        "walk_forward_choices": walk_choices,
        "latest_bull_mix": walk_choices[-1]["bull_mix"] if walk_choices else None,
        "latest_bear_mix": walk_choices[-1]["bear_mix"] if walk_choices else None,
        "latest_n": walk_choices[-1]["n"] if walk_choices else None,
        "start": str(state["index"][0].date()),
        "end": str(state["index"][-1].date()),
        "names": len(state["tickers"]),
        "chosen_n": chosen["n"],
        "chosen_bull_mix": chosen["bull_mix"],
        "chosen_bear_mix": chosen["bear_mix"],
        "chosen_pre_sharpe": chosen["pre_sharpe"],
        "chosen_return": window_return(chosen["equity"]),
        "chosen_holdout": window_return(chosen["equity"], TRAIN_END),
        "chosen_sharpe": float(sharpe_ratio(chosen["returns"])),
        "live_return": window_return(live_equity),
        "live_holdout": window_return(live_equity, TRAIN_END),
        "pasted_mix_return": window_return(pasted_equity),
        "pasted_mix_holdout": window_return(pasted_equity, TRAIN_END),
        "fixed_20_80_return": window_return(fixed_equity),
        "spy_return": window_return(spy),
        "spy_holdout": window_return(spy, TRAIN_END),
        "years_ahead_chosen": int(sum(1 for row in years if row["chosen"] > row["spy"])),
        "years_ahead_live": int(sum(1 for row in years if row["live"] > row["spy"])),
        "years_ahead_walk_forward": int(
            sum(
                1
                for row in years
                if row["year"] >= WALK_START_YEAR
                and row["walk_forward"] is not None
                and row["spy_walk_forward"] is not None
                and row["walk_forward"] > row["spy_walk_forward"]
            )
        ),
        "search": [{k: v for k, v in row.items()} for row in rows],
        "years": years,
        "price_sources": {
            "yahoo_names": panels["price_note"]["yahoo_names"],
            "kept_history_names": panels["price_note"]["kept_history_names"],
        },
        "live_config_changed": False,
    }
    out = ROOT / "data" / "us" / "processed" / "pit_bull_bear.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in result if k not in {"years", "search"}}, indent=2))
    print("wrote", out)
    return result


if __name__ == "__main__":
    run()
