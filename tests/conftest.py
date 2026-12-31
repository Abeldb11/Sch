"""Shared fixtures for the discrete Schrödinger Bridge test suite."""

import numpy as np
import pytest

BASELINE_K = np.array(
    [
        [0.75, 0.25, 0.00, 0.00],
        [0.25, 0.50, 0.25, 0.00],
        [0.00, 0.25, 0.50, 0.25],
        [0.00, 0.00, 0.25, 0.75],
    ],
    dtype=float,
)
BASELINE_U = np.array([0.5, 0.5, 0.0, 0.0], dtype=float)
BASELINE_V = np.array([0.0, 0.0, 0.4, 0.6], dtype=float)
BASELINE_T = 3


@pytest.fixture
def baseline():
    return BASELINE_K.copy(), BASELINE_U.copy(), BASELINE_V.copy(), BASELINE_T