"""The bull or bear label uses only the prior close."""

import pandas as pd

from analytics.bull_bear import bull_labels


def test_bull_label_ignores_the_session_close():
    index = pd.bdate_range("2020-01-01", periods=8)
    spy = pd.Series([10.0, 10.0, 10.0, 10.0, 10.0, 20.0, 10.0, 10.0], index=index)
    labels = bull_labels(spy, index, window=3)
    changed = spy.copy()
    changed.iloc[5] = 1.0
    revised = bull_labels(changed, index, window=3)
    # Changing the sixth close can change only a later session's label.
    pd.testing.assert_series_equal(labels.iloc[:6], revised.iloc[:6])
    assert labels.iloc[6] != revised.iloc[6]
