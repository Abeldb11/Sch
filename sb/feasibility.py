"""Exact support feasibility check via Edmonds-Karp max-flow and residual analysis."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import numpy as np


@dataclass(frozen=True)
class FeasibilityResult:
    status: str  # "infeasible" | "feasible_interior" | "feasible_boundary"
    max_flow: float
    forced_zeros: list[tuple[int, int]] = field(default_factory=list)
    blocking_starts: list[int] = field(default_factory=list)
    reachable_ends: list[int] = field(default_factory=list)


def _edmonds_karp(
    capacity: list[list[float]],
    source: int,
    sink: int,
    eps: float = 1e-12,
) -> tuple[float, list[list[float]]]:
    """Compute maximum s-t flow from scratch using Edmonds-Karp (BFS)."""
    num_nodes = len(capacity)
    flow = [[0.0] * num_nodes for _ in range(num_nodes)]
    total_flow = 0.0

    while True:
        parent = [-1] * num_nodes
        parent[source] = source
        queue = deque([source])

        while queue and parent[sink] == -1:
            u = queue.popleft()
            for v in range(num_nodes):
                if parent[v] == -1 and capacity[u][v] - flow[u][v] > eps:
                    parent[v] = u
                    queue.append(v)

        if parent[sink] == -1:
            break

        # Find bottleneck along augmenting path
        bottleneck = float("inf")
        v = sink
        while v != source:
            u = parent[v]
            bottleneck = min(bottleneck, capacity[u][v] - flow[u][v])
            v = u

        # Augment flow
        v = sink
        while v != source:
            u = parent[v]
            flow[u][v] += bottleneck
            flow[v][u] -= bottleneck
            v = u

        total_flow += bottleneck

    return total_flow, flow


def _bfs_reachable(
    capacity: list[list[float]],
    flow: list[list[float]],
    start: int,
    allowed_nodes: set[int],
    eps: float = 1e-12,
) -> set[int]:
    """Return nodes reachable from `start` in the residual graph within `allowed_nodes`."""
    visited = {start}
    queue = deque([start])
    while queue:
        u = queue.popleft()
        for v in allowed_nodes:
            if v not in visited and capacity[u][v] - flow[u][v] > eps:
                visited.add(v)
                queue.append(v)
    return visited


def check_feasibility(
    M: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    *,
    tol: float = 1e-9,
    eps: float = 1e-12,
) -> FeasibilityResult:
    """Check exact feasibility and detect forced-zero supported pairs.

    Network layout:
        0              : source
        1 .. n         : start states i (edge source -> i has capacity u[i])
        n+1 .. 2n      : end states j   (edge j -> sink has capacity v[j])
        2n+1           : sink
        start i -> end j has capacity inf whenever M[i, j] > 0, u[i] > 0, v[j] > 0.
    """
    M_arr = np.asarray(M, dtype=float)
    u_arr = np.asarray(u, dtype=float)
    v_arr = np.asarray(v, dtype=float)
    n = M_arr.shape[0]

    source = 0
    sink = 2 * n + 1
    num_nodes = 2 * n + 2
    capacity = [[0.0] * num_nodes for _ in range(num_nodes)]

    supported_pairs: list[tuple[int, int]] = []
    for i in range(n):
        if u_arr[i] > eps:
            capacity[source][1 + i] = float(u_arr[i])
    for j in range(n):
        if v_arr[j] > eps:
            capacity[1 + n + j][sink] = float(v_arr[j])
    for i in range(n):
        if u_arr[i] <= eps:
            continue
        for j in range(n):
            if v_arr[j] > eps and M_arr[i, j] > 0.0:
                capacity[1 + i][1 + n + j] = float("inf")
                supported_pairs.append((i, j))

    max_flow, flow = _edmonds_karp(capacity, source, sink, eps=eps)

    if abs(max_flow - 1.0) > tol:
        all_nodes = set(range(num_nodes))
        reachable = _bfs_reachable(capacity, flow, source, all_nodes, eps=eps)
        blocking_starts = [i for i in range(n) if (1 + i) in reachable and u_arr[i] > eps]
        reachable_ends = [j for j in range(n) if (1 + n + j) in reachable and v_arr[j] > eps]
        return FeasibilityResult(
            status="infeasible",
            max_flow=max_flow,
            blocking_starts=blocking_starts,
            reachable_ends=reachable_ends,
        )

    # Identify supported pairs that must carry zero mass:
    # A pair (i, j) with zero flow can carry positive mass iff there is a
    # residual path from end j back to start i within the bipartite subgraph.
    bipartite_nodes = set(range(1, 2 * n + 1))
    forced_zeros: list[tuple[int, int]] = []
    for i, j in supported_pairs:
        u_node = 1 + i
        v_node = 1 + n + j
        if flow[u_node][v_node] <= eps:
            reachable_from_j = _bfs_reachable(capacity, flow, v_node, bipartite_nodes, eps=eps)
            if u_node not in reachable_from_j:
                forced_zeros.append((i, j))

    status = "feasible_boundary" if forced_zeros else "feasible_interior"
    return FeasibilityResult(
        status=status,
        max_flow=max_flow,
        forced_zeros=forced_zeros,
    )