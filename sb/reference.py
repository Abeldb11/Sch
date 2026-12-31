"""Reference Markov chain powers and endpoint joint distribution."""

from __future__ import annotations

import numpy as np


def kernel_powers(K: np.ndarray, T: int) -> list[np.ndarray]:
    """Return [I, K, K^2, ..., K^T] computed iteratively."""
    K_arr = np.asarray(K, dtype=float)
    n = K_arr.shape[0]
    powers = [np.eye(n, dtype=float)]
    for _ in range(T):
        powers.append(powers[-1] @ K_arr)
    return powers


def reference_joint(
    K: np.ndarray,
    u: np.ndarray,
    T: int,
    powers: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Return the reference endpoint joint M[i, j] = u[i] * (K^T)[i, j]."""
    u_arr = np.asarray(u, dtype=float)
    K_T = kernel_powers(K, T)[-1] if powers is None else powers[T]
    return u_arr[:, None] * K_T