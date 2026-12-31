# Discrete Schrödinger Bridge

A NumPy implementation of the discrete Schrödinger Bridge problem: finding the path distribution $P$ closest in $\mathrm{KL}(P \| R)$ to a reference Markov chain $R$ (kernel $K$, horizon $T$) given start distribution $u$ and target distribution $v$.

## What's Included

- **Core Solver (`sb/`)**
  - `validate.py`: Strict validation of $K, u, v, T$ (no silent renormalisation).
  - `reference.py`: Computes kernel powers $[I, K, \dots, K^T]$ and reference joint $M = u \cdot K^T$.
  - `feasibility.py`: Exact Edmonds–Karp max-flow check that detects infeasible problems (with min-cut diagnostics) and forced-zero pairs on boundary-feasible problems.
  - `ipf.py`: Row-first Iterative Proportional Fitting solver with optional forced-zero pruning (`prune=True`), which resolves boundary stalling (e.g., `T=2` `.5/.5` converges in 1 sweep instead of stalling at $O(1/\text{sweeps})$).
  - `paths.py`: Conditioned bridge transitions, reproducible Monte Carlo path sampling, and exact intermediate state marginals.
- **Experiments (`experiments/`)**
  - `run.py` & `configs/experiments.json`: Runs all 8 lab and capstone experiments from a single config file and writes artifacts (`config.json`, `history.csv`, `joint.csv`, `summary.json`, `paths.csv`) to `evidence/<name>/`.
  - `brownian.py`: Continuous Brownian bridge simulation (fixed and joint endpoints).
- **Tests (`tests/`)**: Automated `pytest` suite covering input validation, workbook benchmarks, max-flow feasibility (including Hall-violation cases), sampling statistics, and exact 256-path enumeration verifying $\mathrm{KL}(P \| R) = \mathrm{KL}(Q \| M) \approx 1.9299$ nats.

## Quickstart

```bash
# 1. Setup
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Run tests
pytest -v

# 3. Run all experiments (or filter with --name)
python -m experiments.run
python -m experiments.run --name baseline stretch_cap200 stretch_pruned

# 4. Run Brownian bridge 
python -m experiments.brownian