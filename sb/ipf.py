"""Iterative Proportional Fitting (IPF) solver for the endpoint joint Q."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from .feasibility import FeasibilityResult, check_feasibility


@dataclass
class IPFResult:
    joint: np.ndarray
    history: list[float]
    status: str  # "converged" | "iteration_cap" | "infeasible" | "support_failure"
    iterations: int
    feasibility: FeasibilityResult | None = field(default=None)


def fit_joint(
    M: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    tol: float = 1e-6,
    cap: int = 200,
    *,
    prune: bool = False,
    check_support: bool = True,
) -> IPFResult:
    """Fit joint Q closest in KL to M with row sums u and column sums v.

    Rows are scaled first, then columns, with residual measured after the full sweep.
    Plain IPF behaviour is the default (`prune=False`); pass `prune=True` to zero
    out forced-zero pairs identified by the exact max-flow check.
    """
    Q = np.array(M, dtype=float, copy=True)
    u_arr = np.asarray(u, dtype=float)
    v_arr = np.asarray(v, dtype=float)

    # Zero out rows where u == 0 and columns where v == 0
    Q[u_arr == 0.0, :] = 0.0
    Q[:, v_arr == 0.0] = 0.0

    # Immediate support checks (positive target with zero available mass)
    if np.any((u_arr > 0.0) & (Q.sum(axis=1) == 0.0)) or np.any(
        (v_arr > 0.0) & (Q.sum(axis=0) == 0.0)
    ):
        return IPFResult(joint=Q, history=[], status="support_failure", iterations=0)

    feas_result: FeasibilityResult | None = None
    if check_support or prune:
        feas_result = check_feasibility(Q, u_arr, v_arr)
        if feas_result.status == "infeasible":
            return IPFResult(
                joint=Q,
                history=[],
                status="infeasible",
                iterations=0,
                feasibility=feas_result,
            )
        if prune and feas_result.forced_zeros:
            for i, j in feas_result.forced_zeros:
                Q[i, j] = 0.0

    history: list[float] = []
    for sweep in range(1, cap + 1):
        # 1. Scale rows
        row_sums = Q.sum(axis=1)
        pos_u = u_arr > 0.0
        if np.any(pos_u & (row_sums == 0.0)):
            return IPFResult(
                joint=Q,
                history=history,
                status="support_failure",
                iterations=sweep,
                feasibility=feas_result,
            )
        scale_r = np.zeros_like(u_arr)
        scale_r[pos_u] = u_arr[pos_u] / row_sums[pos_u]
        Q *= scale_r[:, None]

        # 2. Scale columns
        col_sums = Q.sum(axis=0)
        pos_v = v_arr > 0.0
        if np.any(pos_v & (col_sums == 0.0)):
            return IPFResult(
                joint=Q,
                history=history,
                status="support_failure",
                iterations=sweep,
                feasibility=feas_result,
            )
        scale_c = np.zeros_like(v_arr)
        scale_c[pos_v] = v_arr[pos_v] / col_sums[pos_v]
        Q *= scale_c[None, :]

        # 3. Measure residual after full sweep
        row_err = float(np.max(np.abs(Q.sum(axis=1) - u_arr)))
        col_err = float(np.max(np.abs(Q.sum(axis=0) - v_arr)))
        residual = max(row_err, col_err)
        history.append(residual)

        if residual <= tol:
            return IPFResult(
                joint=Q,
                history=history,
                status="converged",
                iterations=sweep,
                feasibility=feas_result,
            )

    return IPFResult(
        joint=Q,
        history=history,
        status="iteration_cap",
        iterations=cap,
        feasibility=feas_result,
    )