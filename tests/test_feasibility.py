"""Tests for the exact max-flow feasibility and forced-zero check."""

import numpy as np

from sb.feasibility import check_feasibility
from sb.reference import reference_joint


def test_feasible_interior_baseline(baseline):
    K, u, v, T = baseline
    M = reference_joint(K, u, T)
    res = check_feasibility(M, u, v)

    assert res.status == "feasible_interior"
    assert np.isclose(res.max_flow, 1.0)
    assert res.forced_zeros == []


def test_feasible_boundary_stretch_t2(baseline):
    K, u, _, _ = baseline
    v_half = np.array([0.0, 0.0, 0.5, 0.5])
    M = reference_joint(K, u, T=2)
    res = check_feasibility(M, u, v_half)

    assert res.status == "feasible_boundary"
    assert np.isclose(res.max_flow, 1.0)
    assert res.forced_zeros == [(1, 2)]  # B -> C is forced zero


def test_infeasible_original_target_t2(baseline):
    K, u, v, _ = baseline
    M = reference_joint(K, u, T=2)
    res = check_feasibility(M, u, v)

    assert res.status == "infeasible"
    assert np.isclose(res.max_flow, 0.9)
    assert 0 in res.blocking_starts  # A cannot reach D


def test_passes_single_marginal_bound_but_globally_infeasible():
    """Case where every single start i has enough reachable target mass and
    every single end j has enough reachable source mass, yet no joint exists.

    Starts {0, 1} can only reach end {0}: u_0 + u_1 = 0.6 > v_0 = 0.5,
    even though individually u_0 = 0.3 <= 0.5 and u_1 = 0.3 <= 0.5.
    """
    u = np.array([0.3, 0.3, 0.4])
    v = np.array([0.5, 0.25, 0.25])
    M = np.array(
        [
            [0.3, 0.0, 0.0],
            [0.3, 0.0, 0.0],
            [0.1, 0.15, 0.15],
        ]
    )

    # Single-state necessary bounds all pass:
    for i in range(3):
        assert v[M[i] > 0].sum() >= u[i]
    for j in range(3):
        assert u[M[:, j] > 0].sum() >= v[j]

    # Exact max-flow catches the Hall violation on {0, 1} -> {0}
    res = check_feasibility(M, u, v)
    assert res.status == "infeasible"
    assert np.isclose(res.max_flow, 0.9)
    assert set(res.blocking_starts) == {0, 1}
    assert res.reachable_ends == [0]