from pathlib import Path

import numpy as np
import pandas as pd

from paths import get_paths


def _read_sector(processed_dir: Path, name: str) -> pd.DataFrame | None:
    path = processed_dir / f"sector_{name}.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, index_col=0, parse_dates=True)


def load_strategy_data(market: str | None = None) -> dict[str, pd.DataFrame | pd.Series]:
    from factors.io import keep_factor_columns, keep_sector_names, load_market_caps, load_price_data

    raw_dir, processed_dir = get_paths(market)
    categorizations = pd.read_csv(raw_dir / "categorizations_data.csv", index_col=0)
    price_data = keep_sector_names(load_price_data(market), categorizations)
    market_caps = load_market_caps(market)
    if market_caps.empty:
        # Today's cap is not a historical weight. Leave the panel empty so the
        # book falls back to equal weights among names that were listed.
        market_caps = pd.DataFrame(index=price_data.index, columns=price_data.columns, dtype=float)
    else:
        market_caps = market_caps.reindex(index=price_data.index, columns=price_data.columns)
    sector_market_cap = (
        categorizations.groupby("sector")["market_cap"].sum().sort_values(ascending=False)
    )

    return {
        "price_data": price_data,
        "market_caps": market_caps,
        "dividend_data": keep_sector_names(
            pd.read_csv(raw_dir / "dividend_data.csv", index_col=0, parse_dates=True),
            categorizations,
        ),
        "categorizations": categorizations,
        "factors_combined": keep_factor_columns(
            pd.read_csv(processed_dir / "factors_combined.csv", index_col=0, parse_dates=True),
            categorizations,
        ),
        "sector_value": pd.read_csv(
            processed_dir / "sector_value.csv", index_col=0, parse_dates=True
        ),
        "sector_momentum": pd.read_csv(
            processed_dir / "sector_momentum.csv", index_col=0, parse_dates=True
        ),
        "sector_volatility": pd.read_csv(
            processed_dir / "sector_volatility.csv", index_col=0, parse_dates=True
        ),
        "sector_market_cap": sector_market_cap,
        "sector_dividend": pd.read_csv(
            processed_dir / "sector_dividend.csv", index_col=0, parse_dates=True
        ),
        "sector_growth": _read_sector(processed_dir, "growth"),
        "sector_quality": _read_sector(processed_dir, "quality"),
    }


def normalize_factors(
    factors_combined,
    categorizations,
    sector_value,
    sector_dividend,    # 4th
    sector_momentum,    # 5th
    sector_volatility,  # 6th
    sector_growth=None,
    sector_quality=None,
) -> tuple[pd.DataFrame, list[str]]:
    """Z-score each factor vs its sector mean/std."""
    sector_dfs = {
        "value": sector_value,
        "momentum": sector_momentum,
        "volatility": sector_volatility,
        "dividend": sector_dividend,
        "growth": sector_growth,
        "quality": sector_quality,
    }

    normalized_cols: dict[str, pd.Series] = {}
    tickers: set[str] = set()

    for col in factors_combined.columns:
        ticker, factor = col.rsplit("_", 1)
        tickers.add(ticker)
        sector = categorizations.loc[ticker, "sector"]
        sector_df = sector_dfs.get(factor)
        if sector_df is None:
            normalized_cols[col] = pd.Series(0.0, index=factors_combined.index)
            continue
        mean_col = f"{sector}_mean"
        std_col = f"{sector}_std"
        spread = sector_df[std_col].replace(0, np.nan)
        zscore = (factors_combined[col] - sector_df[mean_col]) / spread
        normalized_cols[col] = zscore.replace([np.inf, -np.inf], np.nan)

    return pd.DataFrame(normalized_cols, index=factors_combined.index), sorted(tickers)


def _factor_zscore(normalized: pd.DataFrame, ticker: str, factor: str) -> pd.Series:
    """Return the normalized z-score. A missing score stays missing."""
    col = f"{ticker}_{factor}"
    if col in normalized.columns:
        return normalized[col]
    return pd.Series(np.nan, index=normalized.index)


def combine_final_score(
    normalized: pd.DataFrame,
    tickers: list[str],
    momentum_weightage: float,
    value_weightage: float,
    volatility_weightage: float,
    dividend_weightage: float,
    growth_weightage: float = 0.0,
    quality_weightage: float = 0.0,
) -> pd.DataFrame:
    """Blend normalized factor z-scores into one score per ticker.

    A factor with a nonzero weight must be present. A missing z-score is not
    replaced with zero, and a name with a missing required factor is not ranked.
    """
    weights = {
        "momentum": momentum_weightage,
        "value": value_weightage,
        "volatility": volatility_weightage,
        "dividend": dividend_weightage,
        "growth": growth_weightage,
        "quality": quality_weightage,
    }
    final_score = pd.DataFrame(index=normalized.index)
    for ticker in tickers:
        total = pd.Series(0.0, index=normalized.index)
        missing = pd.Series(False, index=normalized.index)
        for factor, weight in weights.items():
            if weight == 0:
                continue
            zscore = _factor_zscore(normalized, ticker, factor)
            missing = missing | zscore.isna()
            total = total + weight * zscore
        final_score[ticker] = total.where(~missing)
    return final_score


def factor_strategy(
    factors_combined: pd.DataFrame,
    categorizations: pd.DataFrame,
    sector_value: pd.DataFrame,
    sector_momentum: pd.DataFrame,
    sector_volatility: pd.DataFrame,
    sector_dividend: pd.DataFrame,
    sector_growth: pd.DataFrame | None = None,
    sector_quality: pd.DataFrame | None = None,
    momentum_weightage: float = 0.4,
    value_weightage: float = 0.3,
    volatility_weightage: float = 0.3,
    dividend_weightage: float = 0.0,
    growth_weightage: float = 0.0,
    quality_weightage: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Z-score normalize factors by sector, then combine into a weighted final score."""
    normalized, tickers = normalize_factors(
        factors_combined,
        categorizations,
        sector_value,
        sector_dividend,
        sector_momentum,
        sector_volatility,
        sector_growth,
        sector_quality,
    )
    final_score = combine_final_score(
        normalized,
        tickers,
        momentum_weightage,
        value_weightage,
        volatility_weightage,
        dividend_weightage,
        growth_weightage,
        quality_weightage,
    )
    return normalized, final_score


def _cap_sector_weights(raw: pd.Series, max_weight: float = 0.35) -> pd.Series:
    """Cap sector weights and redistribute excess proportionally."""
    weights = raw.astype(float).copy()
    while (weights > max_weight + 1e-12).any():
        over = weights > max_weight
        excess = (weights[over] - max_weight).sum()
        weights[over] = max_weight
        under = ~over
        if not under.any() or excess <= 0:
            break
        weights[under] += excess * (weights[under] / weights[under].sum())
    return weights


def listed_span(prices: pd.DataFrame) -> pd.DataFrame:
    """True only between a name's first and last real price, inclusive.

    A blank before the first print means the name does not exist yet.
    A blank after the last print means it is gone. A hole in between does not.
    """
    has_price = prices.notna()
    started = has_price.cummax()
    still_listed = has_price.iloc[::-1].cummax().iloc[::-1]
    return started & still_listed


def hide_unlisted(score: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Drop a score where the name has no listed history yet or any longer."""
    listed = listed_span(prices).reindex(index=score.index, columns=score.columns)
    listed = listed.fillna(False).astype(bool)
    return score.where(listed)


def _rankable(row: np.ndarray) -> bool:
    """False when the cross-section cannot tell the names apart."""
    finite = row[np.isfinite(row)]
    if finite.size < 2:
        return False
    return bool(np.unique(np.round(finite, 10)).size >= 2)


def select_sector_best_weights(
    final_score: pd.DataFrame,
    categorizations: pd.DataFrame,
    sector_market_cap: pd.Series | pd.DataFrame | None = None,
    max_sector_weight: float = 1.0,
    top_n_per_sector: int = 1,
    market_caps: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Pick top N tickers per sector by score.

    Sector and name weights use that session's market cap. A name with no
    price is not in the sector budget. Today's cap is not used. If the
    session's caps are missing, the selected names share the sector equally.
    A cross-section with no usable score, or with every score tied, does not
    open a new book.
    """
    if top_n_per_sector < 1:
        raise ValueError("top_n_per_sector must be at least 1")

    if market_caps is None and isinstance(sector_market_cap, pd.DataFrame):
        market_caps = sector_market_cap
    # A single cap for the whole history is today's cap. Do not use it.
    if market_caps is None:
        market_caps = pd.DataFrame(index=final_score.index, columns=final_score.columns, dtype=float)
    else:
        market_caps = market_caps.reindex(index=final_score.index, columns=final_score.columns)

    ticker_to_sector = categorizations["sector"]
    columns = list(final_score.columns)
    position = {ticker: i for i, ticker in enumerate(columns)}
    sector_members = []
    sectors = []
    for ticker in columns:
        if ticker in ticker_to_sector.index:
            sector = ticker_to_sector.loc[ticker]
            if sector not in sectors:
                sectors.append(sector)
    for sector in sectors:
        members = [
            position[ticker]
            for ticker in ticker_to_sector[ticker_to_sector == sector].index
            if ticker in position
        ]
        if members:
            sector_members.append((sector, np.asarray(members, dtype=int)))

    scores = final_score.to_numpy(dtype=float)
    caps = market_caps.to_numpy(dtype=float)
    out = np.zeros(scores.shape, dtype=float)
    current = np.zeros(scores.shape[1], dtype=float)
    previous: tuple[int, ...] | None = None

    for i, row in enumerate(scores):
        if not _rankable(row):
            out[i] = current
            continue
        chosen: list[tuple[str, np.ndarray]] = []
        chosen_ids: list[int] = []
        sector_caps = {}
        for sector, members in sector_members:
            values = row[members]
            valid = np.flatnonzero(np.isfinite(values))
            if valid.size == 0:
                continue
            order = np.argsort(-values[valid], kind="stable")
            picked = members[valid[order[:top_n_per_sector]]]
            chosen.append((sector, picked))
            chosen_ids.extend(picked.tolist())
            listed_caps = caps[i, members]
            listed_caps = listed_caps[np.isfinite(listed_caps) & (listed_caps > 0)]
            sector_caps[sector] = float(listed_caps.sum()) if listed_caps.size else 0.0

        selection = tuple(sorted(chosen_ids))
        if selection and selection != previous:
            previous = selection
            current = np.zeros(scores.shape[1], dtype=float)
            sector_names = [sector for sector, _ in chosen]
            raw = pd.Series({sector: sector_caps[sector] for sector in sector_names}, dtype=float)
            if float(raw.sum()) <= 0:
                raw = pd.Series(1.0, index=sector_names)
            sector_w = _cap_sector_weights(raw / raw.sum(), max_sector_weight)
            for sector, picked in chosen:
                picked_caps = caps[i, picked]
                usable = np.isfinite(picked_caps) & (picked_caps > 0)
                if usable.all() and picked_caps.sum() > 0:
                    weights = picked_caps / picked_caps.sum()
                else:
                    weights = np.ones(len(picked)) / len(picked)
                current[picked] = float(sector_w.loc[sector]) * weights
        out[i] = current

    return pd.DataFrame(out, index=final_score.index, columns=final_score.columns)
