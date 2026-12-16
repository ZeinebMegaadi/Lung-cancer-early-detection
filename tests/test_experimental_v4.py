"""Building blocks of scripts/experimental_v4.py (exploratory; not part of final_v1)."""

import numpy as np
import pandas as pd

from scripts.experimental_v4 import band_of, newcombe


def test_band_of_is_right_closed_and_marks_missing_age():
    b, lab = band_of(pd.Series([18, 49, 50, 85, np.nan]), [17, 49, 85])
    assert lab == ["18-49", "50-85"]
    assert b.tolist() == ["18-49", "18-49", "50-85", "50-85", "unknown age"]


def test_newcombe_interval_contains_the_difference_and_is_antisymmetric():
    d, lo, hi = newcombe(53, 122, 222, 337)
    assert lo < d < hi and np.isclose(d, 53 / 122 - 222 / 337)
    d2, lo2, hi2 = newcombe(222, 337, 53, 122)
    assert np.isclose(d2, -d) and np.isclose(lo2, -hi) and np.isclose(hi2, -lo)
