"""Exact enumeration of all 4^4 = 256 paths for T=3 to verify KL(P||R) == KL(Q||M)."""

from itertools import product
import numpy as np

from sb.ipf import fit_joint
from sb.paths import step_probs
from sb.reference import kernel_powers, reference_joint


def test_exact_path_law_and_kl_identity(baseline):
    K, u, v, T = baseline
    powers = kernel_powers(K, T)
    M = reference_joint(K, u, T, powers=powers)
    Q = fit_joint(M, u, v, tol=1e-12, cap=500).joint
    Q = Q / Q.sum()

    total_p = 0.0
    kl_paths = 0.0

    for path in product(range(4), repeat=T + 1):
        i, j = path[0], path[-1]
        r_path = u[i] * K[path[0], path[1]] * K[path[1], path[2]] * K[path[2], path[3]]

        if Q[i, j] == 0.0 or r_path == 0.0:
            p_path = 0.0
        else:
            p_path = Q[i, j]
            for t in range(T):
                probs = step_probs(path[t], j, T - t, powers)
                p_path *= probs[path[t + 1]]

            expected_p = Q[i, j] * r_path / M[i, j]
            assert np.isclose(p_path, expected_p, atol=1e-12)
            kl_paths += p_path * np.log(p_path / r_path)

        total_p += p_path

    assert np.isclose(total_p, 1.0, atol=1e-12)

    mask = Q > 0.0
    kl_joint = float(np.sum(Q[mask] * np.log(Q[mask] / M[mask])))
    assert np.isclose(kl_paths, kl_joint, atol=1e-12)
    assert np.isclose(kl_paths, 1.9299, atol=1e-4)