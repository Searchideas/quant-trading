import pandas as pd

from factors.point_in_time import (
    combine_equity_concepts,
    sec_equity,
    splice_before,
    statement_matches_trading_currency,
)


def _fact(end: str, filed: str, val: float) -> dict:
    return {"end": end, "filed": filed, "val": val, "form": "10-K"}


def _company(**concepts) -> dict:
    facts = {}
    for concept, rows in concepts.items():
        facts[concept] = {"units": {"USD": rows}}
    return {"facts": {"us-gaap": facts}}


def test_stale_parent_equity_does_not_hide_later_filings():
    parent = pd.Series(
        {
            pd.Timestamp("2017-02-08"): 10.4e9,
            pd.Timestamp("2019-02-08"): 11.73e9,
        }
    )
    including = pd.Series(
        {
            pd.Timestamp("2018-02-09"): 9.86e9,
            pd.Timestamp("2019-11-08"): 12.3e9,
            pd.Timestamp("2026-10-31"): 23.5e9,
        }
    )
    combined = combine_equity_concepts(parent, including)
    assert combined.loc[pd.Timestamp("2019-02-08")] == 11.73e9
    assert combined.loc[pd.Timestamp("2026-10-31")] == 23.5e9
    assert pd.Timestamp("2018-02-09") not in combined.index


def test_including_equity_fills_only_before_parent_equity_starts():
    parent = pd.Series({pd.Timestamp("2023-08-01"): 75.1e9})
    including = pd.Series(
        {
            pd.Timestamp("2017-02-24"): 70.0e9,
            pd.Timestamp("2023-08-01"): 75.1e9,
        }
    )
    combined = combine_equity_concepts(parent, including)
    assert combined.loc[pd.Timestamp("2017-02-24")] == 70.0e9
    assert combined.loc[pd.Timestamp("2023-08-01")] == 75.1e9


def test_predecessor_equity_stops_when_the_successor_starts():
    successor = pd.Series({pd.Timestamp("2026-08-04"): 265.8e9})
    predecessor = pd.Series(
        {
            pd.Timestamp("2017-02-24"): 170.0e9,
            pd.Timestamp("2026-08-10"): 1.0,
        }
    )
    spliced = splice_before(successor, predecessor)
    assert spliced.loc[pd.Timestamp("2017-02-24")] == 170.0e9
    assert spliced.loc[pd.Timestamp("2026-08-04")] == 265.8e9
    assert pd.Timestamp("2026-08-10") not in spliced.index


def test_foreign_statement_currency_does_not_match(monkeypatch):
    class FakeTicker:
        def get_info(self):
            return {"currency": "SGD", "financialCurrency": "IDR"}

    monkeypatch.setattr("factors.point_in_time.yf.Ticker", lambda symbol: FakeTicker())
    assert statement_matches_trading_currency("P8Z.SI") is False


def test_matching_statement_currency_is_usable(monkeypatch):
    class FakeTicker:
        def get_info(self):
            return {"currency": "SGD", "financialCurrency": "SGD"}

    monkeypatch.setattr("factors.point_in_time.yf.Ticker", lambda symbol: FakeTicker())
    assert statement_matches_trading_currency("D05.SI") is True


def test_sec_equity_uses_including_tag_after_parent_tag_stops():
    company = _company(
        StockholdersEquity=[_fact("2018-12-31", "2019-02-07", 11_730_000_000)],
        StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest=[
            _fact("2025-12-31", "2026-02-10", 23_457_000_000)
        ],
    )
    equity = sec_equity(company)
    assert equity.iloc[-1] == 23_457_000_000
    assert equity.index.max() == pd.Timestamp("2026-02-11")
