"""Tests for input validation."""

import numpy as np
import pytest

from sb.validate import validate


def test_valid_baseline(baseline):
    K, u, v, T = baseline
    validate(K, u, v, T)


def test_unnormalised_marginals(baseline):
    K, u, v, T = baseline
    with pytest.raises(ValueError, match="u does not sum to 1"):
        validate(K, np.array([0.5, 0.4, 0.0, 0.0]), v, T)
    with pytest.raises(ValueError, match="v does not sum to 1"):
        validate(K, u, np.array([0.0, 0.0, 0.5, 0.6]), T)


def test_negative_entries(baseline):
    K, u, v, T = baseline
    K_bad = K.copy()
    K_bad[0, 0] = -0.25
    K_bad[0, 1] = 1.25
    with pytest.raises(ValueError, match="negative"):
        validate(K_bad, u, v, T)
    with pytest.raises(ValueError, match="negative"):
        validate(K, np.array([-0.1, 1.1, 0.0, 0.0]), v, T)


def test_nan_and_inf(baseline):
    K, u, v, T = baseline
    K_nan = K.copy()
    K_nan[1, 1] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        validate(K_nan, u, v, T)
    v_inf = np.array([0.0, 0.0, np.inf, 0.0])
    with pytest.raises(ValueError, match="NaN or infinite"):
        validate(K, u, v_inf, T)


def test_bad_row_sum(baseline):
    K, u, v, T = baseline
    K_bad = K.copy()
    K_bad[2, 2] += 1e-6
    with pytest.raises(ValueError, match="Row 2 of K"):
        validate(K_bad, u, v, T)


def test_wrong_shapes(baseline):
    K, u, v, T = baseline
    with pytest.raises(ValueError, match="square"):
        validate(K[:3, :], u, v, T)
    with pytest.raises(ValueError, match="u must be a 1D array"):
        validate(K, u[:3], v, T)
    with pytest.raises(ValueError, match="v must be a 1D array"):
        validate(K, u, v[:2], T)


@pytest.mark.parametrize("bad_T", [0, -1, 2.5, True, False, "3"])
def test_bad_horizon(baseline, bad_T):
    K, u, v, _ = baseline
    with pytest.raises(ValueError, match="positive integer"):
        validate(K, u, v, bad_T)