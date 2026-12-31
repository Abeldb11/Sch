"""Tests for conditioned transitions, path sampling, and exact time marginals."""

import numpy as np
import pytest

from sb.ipf import fit_joint
from sb.paths import sample_paths, step_probs, time_marginals
from sb.reference import kernel_powers, reference_joint


def test_e8_step_probs(baseline):
    K, _, _, T = baseline
    powers = kernel_powers(K, T)
    # From B (1) toward D (3) with n=3 steps remaining
    probs = step_probs(x=1, j=3, n=3, powers=powers)
    assert np.allclose(probs, [0.0, 2.0 / 7.0, 5.0 / 7.0, 0.0])


def test_step_probs_unreachable_raises(baseline):
    K, _, _, T = baseline
    powers = kernel_powers(K, T)
    with pytest.raises(ValueError, match="Zero transition weight"):
        step_probs(x=0, j=3, n=2, powers=powers)


def test_exact_time_marginals(baseline):
    K, u, v, T = baseline
    powers = kernel_powers(K, T)
    M = reference_joint(K, u, T, powers=powers)
    Q = fit_joint(M, u, v).joint

    m = time_marginals(Q, powers, T)
    assert np.allclose(m[0], u, atol=1e-6)
    assert np.allclose(m[1], [0.123938, 0.560161, 0.315901, 0.0], atol=1e-6)
    assert np.allclose(m[2], [0.0, 0.244472, 0.588733, 0.166795], atol=1e-6)
    assert np.allclose(m[3], v, atol=1e-6)


def test_sampling_invariants_and_statistics(baseline):
    K, u, v, T = baseline
    powers = kernel_powers(K, T)
    M = reference_joint(K, u, T, powers=powers)
    res1 = fit_joint(M, u, v)
    res2 = fit_joint(M, u, v)
    assert np.allclose(res1.joint, res2.joint)

    N = 100_000
    paths_a = sample_paths(res1.joint, powers, T, N=N, seed=42)
    paths_b = sample_paths(res1.joint, powers, T, N=N, seed=42)

    # Reproducibility
    assert np.array_equal(paths_a, paths_b)
    assert paths_a.shape == (N, T + 1)

    # Every sampled transition has positive kernel probability
    for t in range(T):
        assert np.all(K[paths_a[:, t], paths_a[:, t + 1]] > 0.0)

    # Empirical start and end marginals within 4 standard errors
    emp_u = np.bincount(paths_a[:, 0], minlength=4) / N
    emp_v = np.bincount(paths_a[:, -1], minlength=4) / N
    for emp, target in ((emp_u, u), (emp_v, v)):
        se = np.sqrt(np.maximum(target * (1.0 - target), 1e-12) / N)
        assert np.all(np.abs(emp - target) <= 4.0 * se + 1e-12)