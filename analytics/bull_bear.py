"""Choose one factor mix for bull markets and one for bear markets.

A session is bull when SPY's prior close is above its prior 200-session
average. The label uses only prices known before that session. Each mix is
run through the same next-close engine as the live book. The two mixes are
chosen on sessions before 2023. Later sessions are reported and are not
used to choose the mixes. Nothing is written into config.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analytics.leaf_weight_search import engine_returns, factor_matrix, grid, score_frame
from analytics.performance import sharpe_ratio
from backtest.engine import BacktestEngine
from strategy.benchmark import Benchmark
from strategy.factor_strategy import (
    hide_unlisted,
    load_strategy_data,
    normalize_factors,
    select_sector_best_weights,
)

ROOT = Path(__file__).resolve().parents[1]
TRAIN_END = pd.Timestamp("2023-01-01")
TREND_WINDOW = 200
MIN_DAYS = 60
LIVE_MIX = (0.0, 0.7, 0.1, 0.2)


def spy_closes(start: str, end: str) -> pd.Series:
    bench = Benchmark("SPY", start_date=start, end_date=end, initial_capital=100_000.0)
    close = bench.prices.copy()
    close.index = pd.DatetimeIndex(pd.to_datetime(close.index)).tz_localize(None).normalize()
    return close.sort_index()


def bull_labels(
    spy: pd.Series,
    sessions: pd.DatetimeIndex,
    window: int = TREND_WINDOW,
) -> pd.Series:
    """True on a bull session. The label ignores that session's own close."""
    close = spy.sort_index()
    average = close.rolling(window, min_periods=window).mean()
    known = (close > average).shift(1)
    aligned = known.reindex(known.index.union(sessions)).sort_index().ffill()
    return aligned.reindex(sessions)


def _score(parts, mix, index, tickers, prices) -> pd.DataFrame:
    frame = score_frame(parts, mix, index, tickers)
    return hide_unlisted(frame, prices.reindex(index=index, columns=tickers))


def _book(score: pd.DataFrame, data: dict) -> pd.DataFrame:
    return select_sector_best_weights(
        score,
        data["categorizations"],
        max_sector_weight=1.0,
        top_n_per_sector=3,
        market_caps=data["market_caps"],
    )


def _sharpe_on(returns: pd.Series, mask: pd.Series) -> float:
    path = returns[mask.reindex(returns.index).fillna(False)].dropna()
    if len(path) < MIN_DAYS:
        return float("nan")
    return float(sharpe_ratio(path))


def choose_mix(library: dict, returns_index: pd.DatetimeIndex, mask: pd.Series) -> tuple[tuple, float]:
    best_mix = LIVE_MIX
    best = float("-inf")
    for mix, rets in library.items():
        aligned = rets.reindex(returns_index)
        score = _sharpe_on(aligned, mask)
        if np.isfinite(score) and score > best:
            best = score
            best_mix = mix
    if not np.isfinite(best):
        return LIVE_MIX, float("nan")
    return best_mix, best


def stitch(parts, prices, index, tickers, labels: pd.Series, bull_mix, bear_mix) -> pd.DataFrame:
    bull = _score(parts, bull_mix, index, tickers, prices)
    bear = _score(parts, bear_mix, index, tickers, prices)
    use_bull = labels.reindex(index).fillna(False).astype(bool)
    out = bear.copy()
    out.loc[use_bull] = bull.loc[use_bull]
    return out


def window_return(equity: pd.Series, start: pd.Timestamp | None = None) -> float:
    path = equity if start is None else equity[equity.index >= start]
    if len(path) < 2:
        return float("nan")
    return float(path.iloc[-1] / path.iloc[0] - 1.0)


def main() -> None:
    data = load_strategy_data("us")
    normalized, tickers = normalize_factors(
        data["factors_combined"],
        data["categorizations"],
        data["sector_value"],
        data["sector_dividend"],
        data["sector_momentum"],
        data["sector_volatility"],
        data["sector_growth"],
        data["sector_quality"],
    )
    prices = data["price_data"].reindex(index=normalized.index)
    parts = {
        name: factor_matrix(normalized, tickers, name)
        for name in ("momentum", "value", "volatility", "dividend")
    }
    start = (normalized.index[0] - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
    end = (normalized.index[-1] + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    spy = spy_closes(start, end)
    labels = bull_labels(spy, normalized.index).astype("boolean")
    mixes = grid(step=10)
    if LIVE_MIX not in mixes:
        mixes.append(LIVE_MIX)

    library = {}
    for i, mix in enumerate(mixes):
        score = _score(parts, mix, normalized.index, tickers, prices)
        book = _book(score, data)
        library[mix] = engine_returns(prices, book, market="us")
        if (i + 1) % 40 == 0 or i + 1 == len(mixes):
            print(f"mix {i + 1}/{len(mixes)}", flush=True)

    # A signal on day t is filled the next close and earns the close after that.
    earned = labels.shift(2)
    train = pd.Series(normalized.index < TRAIN_END, index=normalized.index)
    bull_train = train & earned.eq(True)
    bear_train = train & earned.eq(False)
    bull_mix, bull_sharpe = choose_mix(library, normalized.index, bull_train)
    bear_mix, bear_sharpe = choose_mix(library, normalized.index, bear_train)

    score = stitch(parts, prices, normalized.index, tickers, labels, bull_mix, bear_mix)
    book = _book(score, data)
    result = BacktestEngine(prices, book, initial_capital=100_000.0, market="us").run()
    live_score = _score(parts, LIVE_MIX, normalized.index, tickers, prices)
    live = BacktestEngine(prices, _book(live_score, data), initial_capital=100_000.0, market="us").run()
    spy_equity = Benchmark(
        "SPY",
        start_date=normalized.index[0].strftime("%Y-%m-%d"),
        end_date=end,
        initial_capital=100_000.0,
    ).equity

    payload = {
        "rule": "Bull when the prior SPY close is above its prior 200-session average.",
        "chosen_on": "sessions before 2023-01-01",
        "reported_from": "2023-01-01",
        "bull_mix": {
            "momentum": bull_mix[0],
            "value": bull_mix[1],
            "volatility": bull_mix[2],
            "dividend": bull_mix[3],
            "train_sharpe": bull_sharpe,
            "train_days": int(bull_train.sum()),
        },
        "bear_mix": {
            "momentum": bear_mix[0],
            "value": bear_mix[1],
            "volatility": bear_mix[2],
            "dividend": bear_mix[3],
            "train_sharpe": bear_sharpe,
            "train_days": int(bear_train.sum()),
        },
        "full_window": {
            "bull_bear": window_return(result["equity"]),
            "live_mix": window_return(live["equity"]),
            "spy": window_return(spy_equity),
        },
        "holdout": {
            "bull_bear": window_return(result["equity"], TRAIN_END),
            "live_mix": window_return(live["equity"], TRAIN_END),
            "spy": window_return(spy_equity, TRAIN_END),
        },
    }
    out = ROOT / "data" / "us" / "processed" / "bull_bear.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    result.to_csv(ROOT / "data" / "us" / "processed" / "bull_bear_backtest.csv")
    print(json.dumps(payload, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
