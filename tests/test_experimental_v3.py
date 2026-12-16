"""Building blocks of scripts/experimental_v3.py (exploratory; not part of final_v1)."""

import numpy as np
import pandas as pd
from scipy import stats

from scripts.experimental_v3 import AgeTimesEver, nb_interval


def test_age_times_ever_uses_the_fit_rows_median_and_zero_for_never_or_unknown():
    fit = pd.DataFrame({"age": [40.0, 60.0, np.nan], "smoking_ever": ["Ever", "Never", "Ever"]})
    t = AgeTimesEver().fit(fit)
    assert t.median_ == 50.0
    new = pd.DataFrame({"age": [70.0, np.nan, 70.0, 70.0], "smoking_ever": ["Ever", "Ever", "Never", "Unknown"]})
    assert t.transform(new).ravel().tolist() == [70.0, 50.0, 0.0, 0.0]


def test_nadeau_bengio_interval_is_wider_than_the_naive_one():
    d = np.random.default_rng(0).normal(0.001, 0.002, 25)
    mean, lo, hi = nb_interval(d)
    naive = stats.t.ppf(0.975, 24) * d.std(ddof=1) / np.sqrt(25)
    assert np.isclose(mean, d.mean()) and np.isclose(hi - mean, mean - lo)
    assert np.isclose((hi - lo) / 2, naive * np.sqrt(1 + 25 / 4))  # (1/J + 1/4) / (1/J) with J = 25
