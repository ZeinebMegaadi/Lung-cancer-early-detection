"""The restricted cubic spline basis used by scripts/experimental_v2.py (exploratory; not part of final_v1)."""

import numpy as np

from scripts.experimental_v2 import RCS


def test_rcs_is_linear_outside_the_outer_knots_and_has_k_minus_1_columns():
    rcs = RCS(4).fit(np.arange(18, 86, dtype=float).reshape(-1, 1))
    assert rcs.transform(np.array([[50.0]])).shape == (1, 3)
    t = rcs.knots_
    for lo, hi in ((0, t[0]), (t[-1], 120)):
        z = rcs.transform(np.linspace(lo, hi, 40).reshape(-1, 1))
        assert np.abs(np.diff(z, 2, axis=0)).max() < 1e-9  # second differences vanish: linear in both tails
    inner = rcs.transform(np.linspace(t[0], t[-1], 40).reshape(-1, 1))
    assert np.abs(np.diff(inner[:, 1:], 2, axis=0)).max() > 1e-6  # and curved between them
