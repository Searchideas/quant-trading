"""Guards for empty scores, tied ranks, listing, units, and the session calendar."""

import numpy as np
import pandas as pd
import pytest

from backtest.costs import singapore_order_fee
from backtest.engine import BacktestEngine
from factors.point_in_time import class_b_equivalent, local_session_prices
from strategy.factor_strategy import combine_final_score, select_sector_best_weights


def test_missing_value_is_not_scored_as_zero():
    index = pd.bdate_range("2020-01-01", periods=3)
    normalized = pd.DataFrame(
        {
            "AAA_value": [np.nan, np.nan, 1.0],
            "AAA_dividend": [0.2, 0.2, 0.2],
            "BBB_value": [np.nan, np.nan, -1.0],
            "BBB_dividend": [-0.2, -0.2, -0.2],
        },
        index=index,
    )
    score = combine_final_score(normalized, ["AAA", "BBB"], 0.0, 0.7, 0.0, 0.3)
    assert score.loc[index[0]].isna().all()
    assert score.loc[index[2], "AAA"] == pytest.approx(0.7 * 1.0 + 0.3 * 0.2)


def test_empty_value_coverage_does_not_open_a_book():
    index = pd.bdate_range("2017-01-03", periods=4)
    score = pd.DataFrame({"AAA": np.nan, "BBB": np.nan}, index=index)
    categories = pd.DataFrame({"sector": ["Tech", "Tech"]}, index=["AAA", "BBB"])
    caps = pd.DataFrame({"AAA": 10.0, "BBB": 20.0}, index=index)
    weights = select_sector_best_weights(score, categories, market_caps=caps, top_n_per_sector=1)
    assert (weights == 0).all().all()


def test_a_tied_cross_section_is_not_traded():
    index = pd.bdate_range("2017-01-03", periods=3)
    score = pd.DataFrame({"AAA": 0.0, "BBB": 0.0}, index=index)
    categories = pd.DataFrame({"sector": ["Tech", "Tech"]}, index=["AAA", "BBB"])
    caps = pd.DataFrame({"AAA": 10.0, "BBB": 20.0}, index=index)
    weights = select_sector_best_weights(score, categories, market_caps=caps, top_n_per_sector=1)
    assert (weights == 0).all().all()


def test_search_weights_do_not_hold_a_name_before_its_first_price():
    index = pd.bdate_range("2022-01-03", periods=4)
    prices = pd.DataFrame({"OLD": [10.0, 10.5, 10.2, 10.4], "NEW": [np.nan, np.nan, 5.0, 5.1]}, index=index)
    score = pd.DataFrame({"OLD": [0.1, 0.2, 0.1, 0.3], "NEW": [9.0, 9.0, 0.0, -0.2]}, index=index)
    from strategy.factor_strategy import hide_unlisted

    hidden = hide_unlisted(score, prices)
    categories = pd.DataFrame({"sector": ["Tech", "Tech"]}, index=["OLD", "NEW"])
    caps = pd.DataFrame({"OLD": [100.0, 100.0, 100.0, 100.0], "NEW": [np.nan, np.nan, 50.0, 50.0]}, index=index)
    weights = select_sector_best_weights(hidden, categories, market_caps=caps, top_n_per_sector=1)
    assert weights.loc[index[0], "NEW"] == 0
    assert weights.loc[index[1], "NEW"] == 0


def test_berkshire_class_a_shares_are_not_divided_into_the_class_b_price():
    class_a = pd.Series([1_400_000.0])
    converted = class_b_equivalent("BRK-B", class_a)
    assert converted.iloc[0] == pytest.approx(1_400_000.0 * 1500)
    book_per_share = 700_000_000_000 / float(converted.iloc[0])
    price = 520.0
    assert book_per_share < price * 5
    assert book_per_share > price / 5


def test_a_session_missing_most_local_prices_is_dropped():
    index = pd.to_datetime(["2022-01-03", "2022-01-04", "2022-01-05"])
    prices = pd.DataFrame(
        {
            "A": [1.0, np.nan, 1.1],
            "B": [2.0, np.nan, 2.1],
            "C": [3.0, 3.0, 3.1],
        },
        index=index,
    )
    kept = local_session_prices(prices)
    assert list(kept.index) == [index[0], index[2]]


def test_a_held_name_without_a_mark_is_not_treated_as_a_zero_return():
    dates = pd.to_datetime(["2026-10-05", "2026-10-06", "2026-10-07", "2026-10-08"])
    prices = pd.DataFrame(
        {"AAA": [100.0, 100.0, np.nan, 110.0], "BBB": [50.0, 50.0, 50.0, 50.0]},
        index=dates,
    )
    weights = pd.DataFrame({"AAA": [1.0, 1.0, 1.0, 1.0], "BBB": [0.0, 0.0, 0.0, 0.0]}, index=dates)
    result = BacktestEngine(prices, weights, initial_capital=100.0).run()
    # The hole is marked at the last close, so the flat day is a real zero,
    # and the next print earns the move from that last close.
    assert result.loc[dates[2], "gross_return"] == pytest.approx(0.0)
    assert result.loc[dates[3], "gross_return"] == pytest.approx(0.10)


def test_saved_berkshire_book_is_not_orders_of_magnitude_above_the_price():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    book_path = root / "data" / "us" / "raw" / "book_data.csv"
    price_path = root / "data" / "us" / "raw" / "valuation_price.csv"
    if not book_path.exists() or not price_path.exists():
        pytest.skip("rebuilt Berkshire files are not in this checkout")
    book = pd.read_csv(book_path, index_col=0, parse_dates=True)
    price = pd.read_csv(price_path, index_col=0, parse_dates=True)
    if "BRK-B" not in book.columns or "BRK-B" not in price.columns:
        pytest.skip("BRK-B is not in the saved universe")
    paired = pd.concat([book["BRK-B"], price["BRK-B"]], axis=1, keys=["book", "price"]).dropna()
    assert not paired.empty
    ratio = paired["book"] / paired["price"]
    assert float(ratio.max()) < 5
    assert float(ratio.min()) > 0.05


def test_saved_calendars_do_not_keep_a_session_missing_most_prices():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    for market in ("us", "sg"):
        path = root / "data" / market / "raw" / "price_data.csv"
        prices = pd.read_csv(path, index_col=0, parse_dates=True)
        coverage = prices.notna().mean(axis=1)
        assert float(coverage.min()) >= 0.5


def test_singapore_fee_uses_the_sgx_schedule():
    fee = singapore_order_fee(5_000)
    # 0.03% commission, 0.03% platform, 0.0075% trading, 0.0325% clearing, then 9% GST.
    expected = (1.5 + 1.5 + 0.375 + 1.625) * 1.09
    assert fee == pytest.approx(expected)
