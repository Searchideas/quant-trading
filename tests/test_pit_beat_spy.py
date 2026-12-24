"""The beat-SPY mix choice uses only earlier sessions."""

import numpy as np
import pandas as pd

from analytics.pit_beat_spy import approximate_pairs, beats_spy, shortlist


def _library(index, early, late):
    return {
        (1.0, 0.0, 0.0, 0.0): early,
        (0.0, 0.0, 0.0, 1.0): late,
    }


def test_a_later_rally_cannot_choose_the_mix():
    index = pd.bdate_range("2022-01-03", periods=160)
    early_mask = index < pd.Timestamp("2023-01-01")
    # Before 2023 the steady book beats the flat SPY path. After 2023 the other
    # book spikes. The choice for 2023 must ignore that spike.
    steady = pd.Series(np.where(np.arange(len(index)) % 2 == 0, 0.004, 0.001), index=index)
    late = pd.Series(0.0005, index=index)
    late.loc[~early_mask] = 0.05
    spy = pd.Series(np.where(np.arange(len(index)) % 2 == 0, 0.0012, -0.0004), index=index)
    earned = pd.Series(True, index=index)
    earned.iloc[::5] = False
    libraries = {n: _library(index, steady, late) for n in range(1, 6)}
    ranked = approximate_pairs(libraries, index, earned, spy, 2023)
    chosen = shortlist(ranked)[0]
    assert chosen["bull_mix"] == (1.0, 0.0, 0.0, 0.0)
    assert chosen["bear_mix"] == (1.0, 0.0, 0.0, 0.0)
    assert chosen["approx_beats"]


def test_beating_spy_requires_both_return_and_sharpe():
    assert beats_spy(0.20, 0.90, 0.10, 0.80)
    assert not beats_spy(0.20, 0.70, 0.10, 0.80)
    assert not beats_spy(0.05, 0.90, 0.10, 0.80)
