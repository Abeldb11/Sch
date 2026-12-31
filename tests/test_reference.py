"""Tests for kernel powers and reference path/joint probabilities (E2, E3)."""

import numpy as np

from sb.reference import kernel_powers, reference_joint


def test_kernel_powers_and_e2(baseline):
    K, u, _, T = baseline
    powers = kernel_powers(K, T)

    assert len(powers) == T + 1
    assert np.allclose(powers[0], np.eye(4))
    assert np.allclose(powers[1], K)
    assert np.allclose(powers[2], K @ K)
    assert np.allclose(powers[3], K @ K @ K)

    # E2: rows of every K^t sum to 1; A cannot reach D in 2 steps
    for P in powers:
        assert np.allclose(P.sum(axis=1), 1.0)
    assert powers[2][0, 3] == 0.0
    assert powers[3][0, 3] > 0.0

    # Reference joint M = u[:, None] * K^T
    M = reference_joint(K, u, T, powers=powers)
    assert np.isclose(M.sum(), 1.0)
    assert np.allclose(M.sum(axis=1), u)


def test_e3_path_probabilities(baseline):
    K, u, _, _ = baseline
    # Path A -> A -> B -> B: 0.5 * 0.75 * 0.25 * 0.5 = 0.046875
    p1 = u[0] * K[0, 0] * K[0, 1] * K[1, 1]
    assert np.isclose(p1, 0.046875)

    # Path A -> A -> B -> C: 0.5 * 0.75 * 0.25 * 0.25 = 0.0234375
    p2 = u[0] * K[0, 0] * K[0, 1] * K[1, 2]
    assert np.isclose(p2, 0.0234375)