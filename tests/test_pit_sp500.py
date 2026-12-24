import pandas as pd

from analytics.pit_sp500 import (
    apply_exit_prices,
    base_ticker,
    drop_share_outliers,
    membership_mask,
    real_splits,
    sector_from_sic,
    total_return_index,
)


def test_membership_uses_the_latest_snapshot_on_or_before_the_session():
    snapshots = pd.DataFrame(
        {
            "date": ["2017-01-03", "2017-01-03", "2017-01-05"],
            "ticker": ["OLD", "KEEP", "KEEP"],
        }
    )
    sessions = pd.DatetimeIndex(["2017-01-03", "2017-01-04", "2017-01-05"])
    mask = membership_mask(snapshots, sessions)
    assert bool(mask.loc["2017-01-04", "OLD"])
    assert not bool(mask.loc["2017-01-05", "OLD"])
    assert bool(mask.loc["2017-01-05", "KEEP"])


def test_a_split_flag_of_one_is_not_a_split():
    splits = pd.Series(
        [1.0, 0.0, 4.0, 0.5],
        index=pd.to_datetime(["2017-01-03", "2017-01-04", "2020-08-31", "2021-01-04"]),
    )
    kept = real_splits(splits)
    assert list(kept.index) == [pd.Timestamp("2020-08-31"), pd.Timestamp("2021-01-04")]
    assert list(kept) == [4.0, 0.5]


def test_total_return_adds_the_dividend_on_the_ex_date():
    close = pd.Series([100.0, 100.0, 110.0], index=pd.date_range("2017-01-03", periods=3))
    dividends = pd.Series([0.0, 2.0, 0.0], index=close.index)
    path = total_return_index(close, dividends)
    assert path.iloc[1] == 102.0
    assert abs(path.iloc[2] / path.iloc[1] - 1.10) < 1e-12


def test_exit_fill_uses_the_next_trade_not_the_carried_close():
    sessions = pd.DatetimeIndex(["2023-03-14", "2023-03-15", "2023-03-16"])
    prices = pd.DataFrame({"SIVB": [106.04, 106.04, 106.04]}, index=sessions)
    gaps = pd.DataFrame(
        {
            "ticker": ["SIVB"],
            "last_member_day": ["2023-03-14"],
            "next_close": [0.40],
        }
    )
    filled = apply_exit_prices(prices, gaps, sessions)
    assert filled.loc["2023-03-14", "SIVB"] == 106.04
    assert filled.loc["2023-03-15", "SIVB"] == 0.40


def test_a_share_count_off_by_a_thousand_is_dropped():
    shares = pd.Series(
        [198_000_000.0, 198_100_000.0, 198_077_418_000.0, 197_500_000.0],
        index=pd.to_datetime(["2016-01-01", "2016-04-01", "2016-07-01", "2016-10-01"]),
    )
    kept = drop_share_outliers(shares)
    assert pd.Timestamp("2016-07-01") not in kept.index
    assert len(kept) == 3


def test_suffixed_dead_ticker_keeps_the_company_symbol():
    assert base_ticker("MON-201806") == "MON"
    assert base_ticker("BRK-B") == "BRK-B"
    assert sector_from_sic(2834) == "Healthcare"
    assert sector_from_sic(6021) == "Financial Services"
