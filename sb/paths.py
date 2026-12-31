"""Conditioned bridge transitions, path sampling, and exact time marginals."""

from __future__ import annotations

import numpy as np


def step_probs(x: int, j: int, n: int, powers: list[np.ndarray]) -> np.ndarray:
    """Return P(X_{t+1} = y | X_t = x, X_T = j) with `n` moves remaining.

    Uses powers = [I, K, K^2, ..., K^T] so K = powers[1].
    """
    if n < 1 or n >= len(powers):
        raise ValueError(f"n must satisfy 1 <= n < len(powers) (got n={n}).")
    K = powers[1]
    w = K[x, :] * powers[n - 1][:, j]
    total = float(w.sum())
    if total <= 0.0:
        raise ValueError(f"Zero transition weight from state {x} to destination {j} in {n} steps.")
    return w / total


def sample_paths(
    Q: np.ndarray,
    powers: list[np.ndarray],
    T: int,
    N: int,
    seed: int | None = None,
) -> np.ndarray:
    """Sample N paths of length T+1 from the discrete Schrödinger bridge."""
    Q_arr = np.asarray(Q, dtype=float)
    q_sum = float(Q_arr.sum())
    if q_sum <= 0.0:
        raise ValueError("Q must have positive total mass.")
    probs_flat = (Q_arr / q_sum).ravel()

    S = Q_arr.shape[0]
    rng = np.random.default_rng(seed)

    # Sample endpoint pairs (i, j)
    pair_indices = rng.choice(S * S, size=N, p=probs_flat)
    starts = pair_indices // S
    ends = pair_indices % S

    paths = np.empty((N, T + 1), dtype=int)
    paths[:, 0] = starts

    # Cache transition distributions for each (n, x, j) encountered
    cache: dict[tuple[int, int, int], np.ndarray] = {}

    for t in range(T):
        moves_left = T - t
        curr = paths[:, t]
        next_states = np.empty(N, dtype=int)

        # Group by (curr_state, end_state) for fast vectorized sampling
        keys = curr * S + ends
        for key in np.unique(keys):
            x = int(key // S)
            j = int(key % S)
            mask = keys == key
            cache_key = (moves_left, x, j)
            if cache_key not in cache:
                cache[cache_key] = step_probs(x, j, moves_left, powers)
            p = cache[cache_key]
            next_states[mask] = rng.choice(S, size=int(mask.sum()), p=p)

        paths[:, t + 1] = next_states

    return paths


def time_marginals(
    Q: np.ndarray,
    powers: list[np.ndarray],
    T: int,
) -> np.ndarray:
    """Compute exact state marginals m_t[x] for t = 0, ..., T without sampling."""
    Q_arr = np.asarray(Q, dtype=float)
    Q_norm = Q_arr / float(Q_arr.sum())
    S = Q_arr.shape[0]
    K_T = powers[T]

    marginals = np.zeros((T + 1, S), dtype=float)
    for t in range(T + 1):
        K_t = powers[t]
        K_rem = powers[T - t]
        for i in range(S):
            for j in range(S):
                q_ij = Q_norm[i, j]
                if q_ij > 0.0:
                    marginals[t] += q_ij * K_t[i, :] * K_rem[:, j] / K_T[i, j]
    return marginals