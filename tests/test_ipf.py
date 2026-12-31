"""Tests for IPF solver against expected workbook and capstone values."""

import numpy as np

from sb.ipf import fit_joint
from sb.reference import reference_joint


def test_baseline_t3(baseline):
    K, u, v, T = baseline
    M = reference_joint(K, u, T)
    res = fit_joint(M, u, v, tol=1e-6, cap=200)

    assert res.status == "converged"
    assert res.iterations == 6
    assert np.isclose(res.history[-1], 3.31e-7, rtol=1e-2)

    expected_block = np.array([[0.268776, 0.231224], [0.131224, 0.368776]])
    assert np.allclose(res.joint[:2, 2:], expected_block, atol=1e-6)

    # Structural invariants: Q >= 0, sums to 1, respects zero pattern of M
    assert np.all(res.joint >= 0.0)
    assert np.isclose(res.joint.sum(), 1.0, atol=1e-6)
    assert np.all(res.joint[M == 0.0] == 0.0)


def test_first_sweep_e7(baseline):
    K, u, v, T = baseline
    M = reference_joint(K, u, T)
    res = fit_joint(M, u, v, tol=1e-6, cap=1)

    assert res.status == "iteration_cap"
    assert res.iterations == 1
    assert np.isclose(res.history[0], 0.105952, atol=1e-6)


def test_c2_horizon_t4(baseline):
    K, u, v, _ = baseline
    M = reference_joint(K, u, T=4)
    res = fit_joint(M, u, v, tol=1e-6, cap=200)

    assert res.status == "converged"
    assert res.iterations == 5
    assert np.isclose(res.joint[0, 3], 0.2525, atol=1e-4)


def test_c3_target_half_half(baseline):
    K, u, _, T = baseline
    v_half = np.array([0.0, 0.0, 0.5, 0.5])
    M = reference_joint(K, u, T)
    res = fit_joint(M, u, v_half, tol=1e-6, cap=200)

    assert res.status == "converged"
    assert res.iterations == 6
    assert np.isclose(res.joint[0, 3], 0.1781, atol=1e-4)


def test_stretch_t2_stalls_without_pruning_and_converges_with_pruning(baseline):
    K, u, _, _ = baseline
    v_half = np.array([0.0, 0.0, 0.5, 0.5])
    M = reference_joint(K, u, T=2)

    res_200 = fit_joint(M, u, v_half, tol=1e-6, cap=200, prune=False)
    assert res_200.status == "iteration_cap"
    assert np.isclose(res_200.history[-1], 1.25e-3, rtol=1e-2)

    res_2000 = fit_joint(M, u, v_half, tol=1e-6, cap=2000, prune=False)
    assert res_2000.status == "iteration_cap"
    assert np.isclose(res_2000.history[-1], 1.25e-4, rtol=1e-2)

    # With exact support pruning, B->C is removed and IPF converges immediately
    res_pruned = fit_joint(M, u, v_half, tol=1e-6, cap=200, prune=True)
    assert res_pruned.status == "converged"
    assert res_pruned.iterations == 1
    assert res_pruned.joint[1, 2] == 0.0


def test_infeasible_original_target_t2(baseline):
    K, u, v, _ = baseline
    M = reference_joint(K, u, T=2)
    res = fit_joint(M, u, v, tol=1e-6, cap=200)

    assert res.status == "infeasible"


def test_support_failure():
    M = np.array([[0.5, 0.0], [0.0, 0.0]])
    u = np.array([0.5, 0.5])
    v = np.array([0.5, 0.5])
    res = fit_joint(M, u, v)

    assert res.status == "support_failure"