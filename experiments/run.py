"""CLI experiment runner supporting a single combined JSON config file."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any
import numpy as np

from sb.ipf import fit_joint
from sb.paths import sample_paths, time_marginals
from sb.reference import kernel_powers, reference_joint
from sb.validate import validate


def load_configs(config_path: Path, names: list[str] | None = None) -> list[dict[str, Any]]:
    """Load either a single-experiment JSON or a multi-experiment JSON with defaults."""
    with config_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    if "experiments" in raw:
        defaults = raw.get("defaults", {})
        configs = [{**defaults, **exp} for exp in raw["experiments"]]
    else:
        configs = [raw]

    if names:
        wanted = set(names)
        configs = [cfg for cfg in configs if cfg["name"] in wanted]
        missing = wanted - {cfg["name"] for cfg in configs}
        if missing:
            raise ValueError(f"Unknown experiment name(s): {sorted(missing)}")

    return configs


def run_single(cfg: dict[str, Any], evidence_root: Path = Path("evidence")) -> Path:
    name = cfg["name"]
    K = np.asarray(cfg["K"], dtype=float)
    u = np.asarray(cfg["u"], dtype=float)
    v = np.asarray(cfg["v"], dtype=float)
    T = int(cfg["T"])
    tol = float(cfg.get("tol", 1e-6))
    cap = int(cfg.get("cap", 200))
    prune = bool(cfg.get("prune", False))
    N = int(cfg.get("N", 10_000))
    seed = int(cfg.get("seed", 42))

    validate(K, u, v, T)

    powers = kernel_powers(K, T)
    M = reference_joint(K, u, T, powers=powers)
    res = fit_joint(M, u, v, tol=tol, cap=cap, prune=prune)

    out_dir = evidence_root / name
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. config.json (resolved parameters including seed)
    resolved_cfg = {**cfg, "seed": seed, "tol": tol, "cap": cap, "prune": prune, "N": N}
    (out_dir / "config.json").write_text(json.dumps(resolved_cfg, indent=2), encoding="utf-8")

    # 2. history.csv
    with (out_dir / "history.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["sweep", "residual"])
        for idx, residual in enumerate(res.history, start=1):
            writer.writerow([idx, f"{residual:.12e}"])

    # 3. joint.csv
    np.savetxt(out_dir / "joint.csv", res.joint, delimiter=",", fmt="%.12e")

    # 4. summary.json & paths.csv
    row_err = float(np.max(np.abs(res.joint.sum(axis=1) - u)))
    col_err = float(np.max(np.abs(res.joint.sum(axis=0) - v)))

    share_at_c_round_2: float | None = None
    kl_q_m: float | None = None
    if res.status in {"converged", "iteration_cap"} and res.joint.sum() > 0.0:
        marginals = time_marginals(res.joint, powers, T)
        if T >= 2 and marginals.shape[1] > 2:
            share_at_c_round_2 = float(marginals[2, 2])
        Q_norm = res.joint / res.joint.sum()
        mask = (Q_norm > 0.0) & (M > 0.0)
        kl_q_m = float(np.sum(Q_norm[mask] * np.log(Q_norm[mask] / M[mask])))

        if N > 0:
            paths = sample_paths(res.joint, powers, T, N=N, seed=seed)
            np.savetxt(out_dir / "paths.csv", paths, delimiter=",", fmt="%d")
    else:
        (out_dir / "paths.csv").write_text("", encoding="utf-8")

    summary = {
        "name": name,
        "status": res.status,
        "sweeps": res.iterations,
        "row_error": row_err,
        "col_error": col_err,
        "a_to_d_mass": float(res.joint[0, 3]) if res.joint.shape == (4, 4) else None,
        "share_at_c_round_2": share_at_c_round_2,
        "kl_q_m": kl_q_m,
        "feasibility_status": res.feasibility.status if res.feasibility else None,
        "forced_zeros": res.feasibility.forced_zeros if res.feasibility else [],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run discrete Schrödinger Bridge experiments.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/configs/experiments.json"),
        help="Path to single or combined JSON config file.",
    )
    parser.add_argument(
        "--name",
        nargs="+",
        default=None,
        help="Optional experiment name(s) to run from a combined config.",
    )
    parser.add_argument("--evidence-dir", type=Path, default=Path("evidence"))
    args = parser.parse_args()

    configs = load_configs(args.config, args.name)
    for cfg in configs:
        out_dir = run_single(cfg, args.evidence_dir)
        print(f"Wrote evidence to {out_dir}")


if __name__ == "__main__":
    main()