"""Brownian bridge demo (E10): fixed endpoints and joint-endpoint extension."""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def simulate_brownian_bridge(
    x: np.ndarray,
    y: np.ndarray,
    n_steps: int = 200,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate Brownian bridges B(t) = W(t) - t W(1) + (1 - t) x + t y on [0, 1]."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, n_steps + 1)
    dt = 1.0 / n_steps
    n_paths = len(x)

    dW = rng.normal(0.0, np.sqrt(dt), size=(n_paths, n_steps))
    W = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(dW, axis=1)], axis=1)

    # W(t) - t * W(1) vanishes at t = 0 and t = 1
    bridge_zero = W - t[None, :] * W[:, -1:]
    paths = bridge_zero + (1.0 - t[None, :]) * x[:, None] + t[None, :] * y[:, None]

    assert np.allclose(paths[:, 0], x)
    assert np.allclose(paths[:, -1], y)
    return t, paths


def main(out_dir: Path = Path("evidence/brownian")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    n_paths = 30

    # 1. Fixed endpoints (x = 0, y = 1)
    t, fixed_paths = simulate_brownian_bridge(
        np.zeros(n_paths), np.ones(n_paths), n_steps=200, seed=42
    )

    # 2. E10 extension: endpoints drawn from a correlated 2D Gaussian joint
    rng = np.random.default_rng(123)
    cov = np.array([[0.25, 0.20], [0.20, 0.25]])
    xy = rng.multivariate_normal(mean=[0.0, 1.5], cov=cov, size=n_paths)
    _, joint_paths = simulate_brownian_bridge(xy[:, 0], xy[:, 1], n_steps=200, seed=43)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for path in fixed_paths:
        axes[0].plot(t, path, alpha=0.5, linewidth=1.0)
    axes[0].set_title("Brownian Bridge (Fixed Endpoints: 0 -> 1)")
    axes[0].set_xlabel("t")
    axes[0].set_ylabel("B(t)")

    for path in joint_paths:
        axes[1].plot(t, path, alpha=0.5, linewidth=1.0)
    axes[1].set_title("Extension: Endpoints Drawn from Joint (x, y)")
    axes[1].set_xlabel("t")

    fig.tight_layout()
    out_path = out_dir / "brownian_bridge.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved Brownian bridge figure to {out_path}")


if __name__ == "__main__":
    main()