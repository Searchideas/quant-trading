"""The point-in-time bull and bear search stays inside each session's members."""

import numpy as np
import pandas as pd

from analytics.pit_bull_bear import choose_mix, prior_mask, score_frame, sharpe_on


def test_a_name_outside_the_index_is_not_scored():
    index = pd.bdate_range("2020-01-02", periods=3)
    tickers = ["IN", "OUT"]
    parts = {
        "momentum": np.zeros((3, 2)),
        "value": np.array([[1.0, 9.0], [1.0, 9.0], [1.0, 9.0]]),
        "volatility": np.zeros((3, 2)),
        "dividend": np.array([[0.5, 0.1], [0.5, 0.1], [0.5, 0.1]]),
    }
    membership = pd.DataFrame({"IN": [True, True, True], "OUT": [False, False, False]}, index=index)
    listed = pd.DataFrame(True, index=index, columns=tickers)
    score = score_frame(parts, (0.0, 0.2, 0.0, 0.8), index, tickers, membership, listed)
    assert score["IN"].notna().all()
    assert score["OUT"].isna().all()


def test_the_mix_choice_ignores_sessions_outside_the_mask():
    index = pd.bdate_range("2022-06-01", periods=180)
    early = pd.Series(index < pd.Timestamp("2023-01-01"), index=index)
    steady = pd.Series(np.where(np.arange(len(index)) % 2 == 0, 0.01, -0.002), index=index)
    late_spike = pd.Series(np.where(np.arange(len(index)) % 2 == 0, 0.002, -0.004), index=index)
    late_spike.loc[~early] = 0.05
    library = {
        (0.0, 1.0, 0.0, 0.0): steady,
        (0.0, 0.0, 0.0, 1.0): late_spike,
    }
    chosen, _score = choose_mix(library, early)
    assert chosen == (0.0, 1.0, 0.0, 0.0)
    assert sharpe_on(steady, early) > sharpe_on(late_spike, early)


def test_a_year_choice_uses_only_earlier_sessions():
    index = pd.bdate_range("2022-12-28", periods=6)
    mask = prior_mask(index, 2023)
    assert bool(mask.loc["2022-12-30"])
    assert not bool(mask.loc["2023-01-02"])
    assert not bool(mask.loc["2023-01-03"])
