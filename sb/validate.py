"""Input validation for discrete Schrödinger Bridge problems."""

from __future__ import annotations

import numpy as np


def validate(
    K: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    T: int,
    *,
    atol: float = 1e-12,
) -> None:
    """Validate transition kernel K, marginals u, v, and horizon T.

    Raises ValueError with a specific message on invalid input.
    Never silently renormalises.
    """
    if isinstance(T, bool) or not isinstance(T, (int, np.integer)) or T <= 0:
        raise ValueError(f"T must be a positive integer (got {T!r}).")

    K_arr = np.asarray(K, dtype=float)
    u_arr = np.asarray(u, dtype=float)
    v_arr = np.asarray(v, dtype=float)

    if K_arr.ndim != 2 or K_arr.shape[0] != K_arr.shape[1] or K_arr.shape[0] == 0:
        raise ValueError(f"K must be a non-empty square 2D array (got shape {K_arr.shape}).")

    n = K_arr.shape[0]
    if u_arr.ndim != 1 or u_arr.shape[0] != n:
        raise ValueError(f"u must be a 1D array of length {n} (got shape {u_arr.shape}).")
    if v_arr.ndim != 1 or v_arr.shape[0] != n:
        raise ValueError(f"v must be a 1D array of length {n} (got shape {v_arr.shape}).")

    for name, arr in (("K", K_arr), ("u", u_arr), ("v", v_arr)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains NaN or infinite values.")
        if np.any(arr < 0.0):
            raise ValueError(f"{name} contains negative entries.")

    row_sums = K_arr.sum(axis=1)
    bad_rows = np.where(~np.isclose(row_sums, 1.0, atol=atol, rtol=0.0))[0]
    if bad_rows.size > 0:
        idx = int(bad_rows[0])
        raise ValueError(
            f"Row {idx} of K does not sum to 1 (sum={row_sums[idx]:.15g}, atol={atol})."
        )

    u_sum = float(u_arr.sum())
    if not np.isclose(u_sum, 1.0, atol=atol, rtol=0.0):
        raise ValueError(f"u does not sum to 1 (sum={u_sum:.15g}, atol={atol}).")

    v_sum = float(v_arr.sum())
    if not np.isclose(v_sum, 1.0, atol=atol, rtol=0.0):
        raise ValueError(f"v does not sum to 1 (sum={v_sum:.15g}, atol={atol}).")