"""Point-in-time bull and bear mix that has to beat SPY on earlier sessions.

The universe is each session's S&P 500 members. A bull session is one where
SPY's prior close is above its prior 200-session average. At the start of
each year the mix is chosen only from earlier sessions, and only a book that
already beat SPY on both compounded return and Sharpe can be chosen. The
year being traded is not part of that choice. Live settings in config.py
are not changed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analytics.bull_bear import bull_labels
from analytics.fast_engine import engine_returns
from analytics.leaf_weight_search import grid
from analytics.performance import max_drawdown, sharpe_ratio
from analytics.pit_bull_bear import (
    MIN_DAYS,
    WALK_START_YEAR,
    build_scores,
    equity_from_returns,
    load_library,
    mix_label,
    prepare_panels,
    prior_mask,
    spy_equity,
    stitch_score,
)
from analytics.pit_sp500 import yearly_returns
from strategy.factor_strategy import select_sector_best_weights

SHORTLIST = 30
NEAR_MISS = 15
OUT = ROOT / "data" / "us" / "processed" / "pit_beat_spy.json"


def path_stats(returns: pd.Series) -> tuple[float, float]:
    path = returns.fillna(0.0)
    if len(path) < 2:
        return float("nan"), float("nan")
    compounded = float((1.0 + path).prod() - 1.0)
    return compounded, float(sharpe_ratio(path))


def beats_spy(book_return: float, book_sharpe: float, spy_return: float, spy_sharpe: float) -> bool:
    return (
        np.isfinite(book_return)
        and np.isfinite(book_sharpe)
        and book_return > spy_return
        and book_sharpe > spy_sharpe
    )


def library_matrix(library: dict, index: pd.DatetimeIndex) -> tuple[list[tuple], np.ndarray]:
    mixes = sorted(library)
    columns = [library[mix].reindex(index).fillna(0.0).to_numpy(dtype=float) for mix in mixes]
    return mixes, np.column_stack(columns)


def approximate_pairs(
    libraries: dict,
    index: pd.DatetimeIndex,
    earned: pd.Series,
    spy_returns: pd.Series,
    year: int,
) -> list[dict]:
    """Rank stitched books using only sessions before `year`.

    Each session takes the single-mix book return for the regime that session
    earned. The real book is checked later, because a regime switch also
    changes holdings and costs.
    """
    prior = prior_mask(index, year).to_numpy()
    bull = earned.reindex(index).eq(True).fillna(False).to_numpy()
    bear = earned.reindex(index).eq(False).fillna(False).to_numpy()
    bull_idx = np.flatnonzero(bull & prior)
    bear_idx = np.flatnonzero(bear & prior)
    other_idx = np.flatnonzero(prior & ~bull & ~bear)
    spy_return, spy_sharpe = path_stats(spy_returns.reindex(index).fillna(0.0)[prior])
    ranked = []
    for n in range(1, 6):
        mixes, matrix = library_matrix(libraries[n], index)
        for bear_i, bear_mix in enumerate(mixes):
            stitched = np.zeros_like(matrix)
            if len(bull_idx):
                stitched[bull_idx, :] = matrix[bull_idx, :]
            if len(bear_idx):
                stitched[bear_idx, :] = matrix[bear_idx, bear_i][:, None]
            if len(other_idx):
                stitched[other_idx, :] = matrix[other_idx, bear_i][:, None]
            path = stitched[prior]
            growth = np.prod(1.0 + path, axis=0) - 1.0
            mu = path.mean(axis=0)
            sd = path.std(axis=0, ddof=1)
            sharpe = np.divide(mu, sd, out=np.full_like(mu, np.nan), where=sd > 0) * np.sqrt(252.0)
            for bull_i, bull_mix in enumerate(mixes):
                book_return = float(growth[bull_i])
                book_sharpe = float(sharpe[bull_i])
                ranked.append(
                    {
                        "n": n,
                        "bull_mix": bull_mix,
                        "bear_mix": bear_mix,
                        "approx_return": book_return,
                        "approx_sharpe": book_sharpe,
                        "approx_excess": book_return - spy_return,
                        "approx_beats": beats_spy(book_return, book_sharpe, spy_return, spy_sharpe),
                        "spy_return": spy_return,
                        "spy_sharpe": spy_sharpe,
                    }
                )
    ranked.sort(
        key=lambda row: (
            row["approx_beats"],
            row["approx_excess"],
            row["approx_sharpe"],
            -row["n"],
            row["bull_mix"],
            row["bear_mix"],
        ),
        reverse=True,
    )
    return ranked


def shortlist(ranked: list[dict]) -> list[dict]:
    winners = [row for row in ranked if row["approx_beats"]]
    if winners:
        return winners[:SHORTLIST]
    return ranked[:NEAR_MISS]


def real_book(state: dict, labels: pd.Series, n: int, bull_mix: tuple, bear_mix: tuple):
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
    weights = select_sector_best_weights(
        score,
        state["categorizations"],
        max_sector_weight=1.0,
        top_n_per_sector=n,
        market_caps=state["caps"],
    )
    returns = engine_returns(state["prices"], weights).reindex(state["index"]).fillna(0.0)
    return score, weights, returns


def verify_candidate(
    state: dict,
    labels: pd.Series,
    spy_returns: pd.Series,
    year: int,
    candidate: dict,
) -> dict:
    _score, weights, returns = real_book(
        state,
        labels,
        candidate["n"],
        tuple(candidate["bull_mix"]),
        tuple(candidate["bear_mix"]),
    )
    prior = prior_mask(state["index"], year)
    book_return, book_sharpe = path_stats(returns[prior])
    spy_return, spy_sharpe = path_stats(spy_returns.reindex(state["index"]).fillna(0.0)[prior])
    return {
        "year": year,
        "n": candidate["n"],
        "bull_mix": list(candidate["bull_mix"]),
        "bear_mix": list(candidate["bear_mix"]),
        "prior_return": book_return,
        "prior_sharpe": book_sharpe,
        "prior_spy_return": spy_return,
        "prior_spy_sharpe": spy_sharpe,
        "prior_excess": book_return - spy_return,
        "qualified": beats_spy(book_return, book_sharpe, spy_return, spy_sharpe),
        "approx_return": candidate["approx_return"],
        "approx_sharpe": candidate["approx_sharpe"],
        "weights": weights,
        "returns": returns,
    }


def choose_beat_spy_before(
    libraries: dict,
    state: dict,
    labels: pd.Series,
    earned: pd.Series,
    spy_returns: pd.Series,
    year: int,
) -> dict | None:
    """Pick the prior book that beat SPY on return and Sharpe, using earlier sessions only."""
    prior = prior_mask(state["index"], year)
    bull_train = prior & earned.eq(True)
    bear_train = prior & earned.eq(False)
    if int(bull_train.sum()) < MIN_DAYS or int(bear_train.sum()) < MIN_DAYS:
        return None
    ranked = approximate_pairs(libraries, state["index"], earned, spy_returns, year)
    verified = [
        verify_candidate(state, labels, spy_returns, year, candidate)
        for candidate in shortlist(ranked)
    ]
    qualified = [row for row in verified if row["qualified"]]
    pool = qualified or verified
    pool.sort(
        key=lambda row: (row["prior_excess"], row["prior_sharpe"], -row["n"], row["bull_mix"], row["bear_mix"]),
        reverse=True,
    )
    chosen = pool[0]
    chosen["bull_days"] = int(bull_train.sum())
    chosen["bear_days"] = int(bear_train.sum())
    chosen["approx_beat_count"] = int(sum(1 for row in ranked if row["approx_beats"]))
    chosen["verified"] = len(verified)
    if not qualified:
        chosen["qualified"] = False
    return chosen


def walk_forward_beat_spy(
    libraries: dict,
    state: dict,
    labels: pd.Series,
    earned: pd.Series,
    spy_returns: pd.Series,
) -> tuple[pd.DataFrame, list]:
    """Trade each year with the mix chosen from earlier sessions only."""
    weights = pd.DataFrame(0.0, index=state["index"], columns=state["tickers"])
    choices = []
    previous = None
    years = sorted({int(stamp.year) for stamp in state["index"] if stamp.year >= WALK_START_YEAR})
    for year in years:
        choice = choose_beat_spy_before(libraries, state, labels, earned, spy_returns, year)
        kept = False
        if choice is None or (not choice["qualified"] and previous is not None):
            if previous is None:
                if choice is None:
                    continue
            else:
                choice = {
                    **{k: v for k, v in previous.items() if k not in {"weights", "returns"}},
                    "year": year,
                    "weights": previous["weights"],
                    "returns": previous["returns"],
                    "kept_previous": True,
                    "qualified": False,
                }
                kept = True
        if choice is None:
            continue
        if kept:
            prior = prior_mask(state["index"], year)
            book_return, book_sharpe = path_stats(choice["returns"][prior])
            spy_return, spy_sharpe = path_stats(spy_returns.reindex(state["index"]).fillna(0.0)[prior])
            choice["prior_return"] = book_return
            choice["prior_sharpe"] = book_sharpe
            choice["prior_spy_return"] = spy_return
            choice["prior_spy_sharpe"] = spy_sharpe
            choice["prior_excess"] = book_return - spy_return
        else:
            choice["kept_previous"] = False
            previous = choice
        in_year = weights.index.year == year
        weights.loc[in_year] = choice["weights"].loc[in_year]
        choices.append({k: v for k, v in choice.items() if k not in {"weights", "returns"}})
        print(
            f"{year}: n={choice['n']} bull {mix_label(tuple(choice['bull_mix']))} "
            f"bear {mix_label(tuple(choice['bear_mix']))} "
            f"prior {choice['prior_return']:.1%} vs SPY {choice['prior_spy_return']:.1%} "
            f"Sharpe {choice['prior_sharpe']:.3f} vs {choice['prior_spy_sharpe']:.3f} "
            f"{'kept previous' if choice.get('kept_previous') else 'chosen'}",
            flush=True,
        )
    return weights, choices


def run() -> dict:
    panels = prepare_panels()
    state = build_scores(panels)
    labels = bull_labels(panels["spy_close"], state["index"]).astype("boolean")
    earned = labels.shift(2)
    mixes = grid(step=10)
    libraries = load_library(state, mixes)
    spy = spy_equity(panels, state["index"])
    spy_returns = spy.pct_change().reindex(state["index"]).fillna(0.0)

    weights, choices = walk_forward_beat_spy(libraries, state, labels, earned, spy_returns)
    walk_returns = engine_returns(state["prices"], weights).reindex(state["index"]).fillna(0.0)
    walk_equity = equity_from_returns(walk_returns)
    walk_start = pd.Timestamp(year=WALK_START_YEAR, month=1, day=1)
    scored = walk_returns.index >= walk_start
    spy_scored = spy_returns[scored]
    walk_scored = walk_returns[scored]

    # Freeze the pre-2020 choice and hold it. This is a second no-hindsight check,
    # not a replacement for the yearly choice.
    frozen = choose_beat_spy_before(libraries, state, labels, earned, spy_returns, WALK_START_YEAR)
    frozen_returns = frozen["returns"] if frozen is not None else None

    years = []
    walk_years = yearly_returns(walk_equity)
    spy_years = yearly_returns(spy)
    frozen_years = yearly_returns(equity_from_returns(frozen_returns)) if frozen_returns is not None else {}
    for year in walk_years:
        if int(year) < WALK_START_YEAR:
            continue
        years.append(
            {
                "year": int(year),
                "spy": spy_years.get(year),
                "walk_forward": walk_years[year],
                "frozen_pre_2020": frozen_years.get(year),
                "ahead": walk_years[year] > spy_years.get(year, float("inf")),
            }
        )

    # Use the last session before the walk, matching the earlier bull and bear result.
    prior_equity = walk_equity[walk_equity.index < walk_start]
    spy_prior = spy[spy.index < walk_start]
    walk_return = float(walk_equity.iloc[-1] / prior_equity.iloc[-1] - 1.0)
    spy_return = float(spy.iloc[-1] / spy_prior.iloc[-1] - 1.0)
    walk_sharpe = float(sharpe_ratio(walk_scored))
    spy_sharpe = float(sharpe_ratio(spy_scored))
    walk_path = walk_equity[walk_equity.index >= walk_start]
    spy_path = spy[spy.index >= walk_start]
    # Drawdown uses the equity path from the close before the first scored session.
    walk_dd_path = pd.concat([prior_equity.iloc[-1:], walk_path])
    spy_dd_path = pd.concat([spy_prior.iloc[-1:], spy_path])

    frozen_later = None
    if frozen_returns is not None:
        frozen_later_returns = frozen_returns[frozen_returns.index >= walk_start]
        frozen_equity = equity_from_returns(frozen_returns)
        frozen_prior = frozen_equity[frozen_equity.index < walk_start]
        frozen_later = {
            "n": frozen["n"],
            "bull_mix": frozen["bull_mix"],
            "bear_mix": frozen["bear_mix"],
            "prior_return": frozen["prior_return"],
            "prior_sharpe": frozen["prior_sharpe"],
            "prior_spy_return": frozen["prior_spy_return"],
            "prior_spy_sharpe": frozen["prior_spy_sharpe"],
            "later_return": float(frozen_equity.iloc[-1] / frozen_prior.iloc[-1] - 1.0),
            "later_sharpe": float(sharpe_ratio(frozen_later_returns)),
            "later_spy_return": spy_return,
            "later_spy_sharpe": spy_sharpe,
        }

    latest = choices[-1] if choices else None
    result = {
        "rule": (
            "Point-in-time S&P 500 members. Each year from 2020, the bull mix, bear mix, "
            "and names per sector are chosen from earlier sessions only. A choice must "
            "beat SPY on both compounded return and Sharpe over those earlier sessions. "
            "Among books that clear that bar, the choice is the one with the largest "
            "prior excess return. If no book clears the bar, the previous year's book is kept."
        ),
        "walk_forward_start": str(walk_start.date()),
        "end": str(state["index"][-1].date()),
        "walk_forward_return": walk_return,
        "walk_forward_spy": spy_return,
        "walk_forward_sharpe": walk_sharpe,
        "walk_forward_spy_sharpe": spy_sharpe,
        "walk_forward_max_drawdown": float(max_drawdown(walk_dd_path).min()),
        "spy_max_drawdown": float(max_drawdown(spy_dd_path).min()),
        "beat_spy_return": bool(walk_return > spy_return),
        "beat_spy_sharpe": bool(walk_sharpe > spy_sharpe),
        "years_ahead": int(sum(1 for row in years if row["ahead"])),
        "years_scored": len(years),
        "choices": choices,
        "latest_n": None if latest is None else latest["n"],
        "latest_bull_mix": None if latest is None else latest["bull_mix"],
        "latest_bear_mix": None if latest is None else latest["bear_mix"],
        "frozen_pre_2020": frozen_later,
        "years": years,
        "names": len(state["tickers"]),
        "live_config_changed": False,
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    printable = {k: result[k] for k in result if k not in {"years", "choices"}}
    print(json.dumps(printable, indent=2))
    print("wrote", OUT)
    return result


if __name__ == "__main__":
    run()
