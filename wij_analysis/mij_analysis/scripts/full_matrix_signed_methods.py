# Derived from ee_backbone_analysis.py; original E-only helpers are unchanged.
# Active preparation, edge construction, ordering, tree paths, and solver are signed adapters.
from __future__ import annotations

import math

import time

from dataclasses import dataclass

from pathlib import Path

from typing import Dict, List, Optional, Set, Tuple, Sequence

import numpy as np

import pandas as pd

EPS = 1e-12

EXCITATORY_POSITIVE_FRACTION_THRESHOLD = 0.5

@dataclass
class BackboneData:
    full_matrix: pd.DataFrame
    labels: List[str]
    excitatory_nodes: List[str]
    positive_matrix: pd.DataFrame
    transition_weights: np.ndarray
    self_weights: np.ndarray
    include_self_connections: bool
    adjacency: Dict[int, List[Tuple[int, float]]]
    node_sign_summary: pd.DataFrame
    self_table: pd.DataFrame

class DSU:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True

def load_matrix(path: Path) -> pd.DataFrame:
    matrix = pd.read_csv(path, index_col=0)
    if list(matrix.index) != list(matrix.columns):
        raise ValueError("Row and column labels differ. Align the matrix before running.")
    return matrix.astype(float)

def outgoing_positive_fraction(row: pd.Series, eps: float = EPS) -> float:
    nonzero = row[row.abs() > eps]
    if len(nonzero) == 0:
        return 0.0
    return float((nonzero > 0).mean())

def is_excitatory_sender(
    node: str,
    matrix: pd.DataFrame,
    threshold: float = EXCITATORY_POSITIVE_FRACTION_THRESHOLD,
) -> bool:
    return outgoing_positive_fraction(matrix.loc[node]) >= threshold

def transition_score(path: List[int], transition_weights: np.ndarray) -> float:
    return float(sum(transition_weights[u, v] for u, v in zip(path[:-1], path[1:])))

def self_score(path: List[int], self_weights: np.ndarray) -> float:
    return float(sum(self_weights[i] for i in path))

def total_score(
    path: List[int],
    transition_weights: np.ndarray,
    self_weights: np.ndarray,
) -> float:
    return transition_score(path, transition_weights) + self_score(path, self_weights)

def path_to_records(
    seed_i: int,
    method: str,
    path: List[int],
    data: BackboneData,
    extra: Optional[dict] = None,
) -> dict:
    extra = extra or {}
    record = {
        "method": method,
        "seed": data.excitatory_nodes[seed_i],
        "length_edges": max(0, len(path) - 1),
        "n_nodes_visited": len(path),
        "transition_weight_sum": transition_score(path, data.transition_weights),
        "summed_weight": total_score(path, data.transition_weights, data.self_weights),
        "terminus": data.excitatory_nodes[path[-1]] if path else data.excitatory_nodes[seed_i],
        "path": " -> ".join(data.excitatory_nodes[i] for i in path),
        **extra,
    }
    if data.include_self_connections:
        record["self_weight_sum"] = self_score(path, data.self_weights)
        record["n_self_connections_included"] = int(
            sum(data.self_weights[i] > EPS for i in path)
        )
    return record

def edges_from_path(seed_i: int, method: str, path: List[int], data: BackboneData) -> List[dict]:
    rows = []
    if data.include_self_connections:
        for node_pos, u in enumerate(path, start=1):
            if data.self_weights[u] <= EPS:
                continue
            rows.append(
                {
                    "method": method,
                    "seed": data.excitatory_nodes[seed_i],
                    "step": node_pos,
                    "edge_type": "self_connection",
                    "sender": data.excitatory_nodes[u],
                    "receiver": data.excitatory_nodes[u],
                    "weight": float(data.self_weights[u]),
                }
            )

    for step, (u, v) in enumerate(zip(path[:-1], path[1:]), start=1):
        rows.append(
            {
                "method": method,
                "seed": data.excitatory_nodes[seed_i],
                "step": step,
                "edge_type": "transition",
                "sender": data.excitatory_nodes[u],
                "receiver": data.excitatory_nodes[v],
                "weight": float(data.transition_weights[u, v]),
            }
        )
    return rows

def describe_backbone_path(
    seed: str,
    method: str,
    comparison: pd.DataFrame,
    data: BackboneData,
    method_labels: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """Print and return a step-by-step walkthrough of one seed/method backbone path.

    Each row is one visited node together with the weight of the edge used to
    reach it and the running cumulative weight, so a single path can be read
    top-to-bottom without cross-referencing the long comparison table. Works
    for any method whose records came from `path_to_records`, i.e. every
    method in this module plus `ordering_path_records` in
    `ee_backbone_ordering.py`.
    """
    rows = comparison[(comparison["seed"] == seed) & (comparison["method"] == method)]
    if rows.empty:
        available_methods = sorted(comparison.loc[comparison["seed"] == seed, "method"].unique())
        if available_methods:
            raise ValueError(
                f"No {method!r} result for seed {seed!r}. "
                f"Methods available for this seed: {available_methods}"
            )
        matches = sorted(s for s in comparison["seed"].unique() if seed.lower() in s.lower())
        raise ValueError(
            f"Seed {seed!r} not found. "
            f"Closest seed names: {matches[:8] if matches else sorted(comparison['seed'].unique())[:8]}"
        )
    record = rows.iloc[0]

    nodes = record["path"].split(" -> ") if record["path"] else [seed]
    node_index = {name: i for i, name in enumerate(data.excitatory_nodes)}

    incoming_weights: List[Optional[float]] = [None]
    cumulative_weights = [0.0]
    running = 0.0
    for u, v in zip(nodes[:-1], nodes[1:]):
        weight = float(data.transition_weights[node_index[u], node_index[v]])
        running += weight
        incoming_weights.append(weight)
        cumulative_weights.append(running)

    table = pd.DataFrame(
        {
            "step": range(1, len(nodes) + 1),
            "node": nodes,
            "incoming_edge_weight": incoming_weights,
            "cumulative_weight": cumulative_weights,
        }
    )

    reported_total = float(record["transition_weight_sum"])
    if abs(running - reported_total) > 1e-6:
        print(
            f"Note: recomputed transition weight ({running:,.4f}) differs from the "
            f"recorded value ({reported_total:,.4f}); check for self-connection weights."
        )

    label = (method_labels or {}).get(method, method)
    name_width = max((len(n) for n in nodes), default=0)

    print(f"{label} path from seed '{seed}'")
    print(
        f"  {len(nodes)} node(s), {max(0, len(nodes) - 1)} edge(s), "
        f"total transition weight = {running:,.4f}\n"
    )
    for _, r in table.iterrows():
        if pd.isna(r["incoming_edge_weight"]):
            print(f"  {int(r['step']):2d}. {r['node']:<{name_width}s}   (start)")
        else:
            print(
                f"  {int(r['step']):2d}. {r['node']:<{name_width}s}   "
                f"+{r['incoming_edge_weight']:>8.4f}   "
                f"cumulative: {r['cumulative_weight']:>10.4f}"
            )

    return table

def greedy_path(seed: int, data: BackboneData) -> List[int]:
    visited = {seed}
    path = [seed]
    cur = seed

    while True:
        candidates = [
            (j, w)
            for j, w in data.adjacency[cur]
            if j not in visited
        ]
        if not candidates:
            break
        candidates.sort(key=lambda x: x[1], reverse=True)
        nxt = candidates[0][0]
        visited.add(nxt)
        path.append(nxt)
        cur = nxt
    return path

def maximum_spanning_tree_edges(
    transition_weights: np.ndarray,
    eps: float = EPS,
) -> List[Tuple[int, int, float]]:
    n = transition_weights.shape[0]
    sym_edges = []
    for i in range(n):
        for j in range(i + 1, n):
            wij = max(float(transition_weights[i, j]), float(transition_weights[j, i]))
            if wij > eps:
                sym_edges.append((wij, i, j))
    sym_edges.sort(reverse=True)

    dsu = DSU(n)
    mst = []
    for w, i, j in sym_edges:
        if dsu.union(i, j):
            mst.append((i, j, w))
            if len(mst) == n - 1:
                break
    return mst

def build_tree_adjacency(
    n: int,
    mst_edges: List[Tuple[int, int, float]],
) -> Dict[int, List[Tuple[int, float]]]:
    tree_adj = {i: [] for i in range(n)}
    for u, v, w in mst_edges:
        tree_adj[u].append((v, w))
        tree_adj[v].append((u, w))
    return tree_adj

def best_mst_path_from_seed(
    seed: int,
    tree_adj: Dict[int, List[Tuple[int, float]]],
    data: BackboneData,
) -> List[int]:
    best_path = [seed]
    best_score = total_score(best_path, data.transition_weights, data.self_weights)

    stack = [(seed, -1, [seed])]
    while stack:
        u, parent, path = stack.pop()
        children = [(v, w) for v, w in tree_adj[u] if v != parent]
        if not children:
            score = total_score(path, data.transition_weights, data.self_weights)
            if score > best_score or (
                abs(score - best_score) <= EPS and len(path) > len(best_path)
            ):
                best_path, best_score = path, score
        for v, _ in children:
            stack.append((v, u, path + [v]))
    return best_path

def branch_bound_path(
    seed: int,
    data: BackboneData,
    time_limit: float = 0.25,
    node_limit: int = 50_000,
) -> Tuple[List[int], float, int, str]:
    start = time.time()
    n = len(data.excitatory_nodes)
    max_extension = np.array(
        [
            max([0.0] + [w + data.self_weights[j] for j, w in data.adjacency[i]])
            for i in range(n)
        ]
    )

    best_path = [seed]
    best_score = total_score(best_path, data.transition_weights, data.self_weights)
    states_seen = 0
    stopped_by = "complete"

    def upper_bound(score: float, current: int, visited: Set[int]) -> float:
        """Admissible optimistic bound on the score reachable from ``current``.

        A continuation from ``current`` through k unvisited nodes uses the edges
        leaving ``current`` and leaving the first k-1 of those nodes. Charging
        ``max_extension[current]`` plus ``max_extension`` for every unvisited node
        therefore dominates any continuation. An earlier version summed only over
        unvisited nodes, which omitted the edge actually leaving ``current`` and so
        could fall below the true achievable score and prune the optimum.
        """
        unvisited = [i for i in range(n) if i not in visited]
        bound = score + float(max_extension[current])
        if unvisited:
            bound += float(max_extension[unvisited].sum())
        return bound

    def dfs(u: int, visited: Set[int], path: List[int], score: float) -> None:
        nonlocal best_score, best_path, states_seen, stopped_by
        states_seen += 1
        if states_seen >= node_limit:
            stopped_by = "node_limit"
            return
        if time.time() - start >= time_limit:
            stopped_by = "time_limit"
            return
        if score > best_score or (
            abs(score - best_score) <= EPS and len(path) > len(best_path)
        ):
            best_score = score
            best_path = path.copy()
        if upper_bound(score, u, visited) <= best_score + EPS:
            return
        for v, w in data.adjacency[u]:
            if v in visited:
                continue
            visited.add(v)
            path.append(v)
            dfs(v, visited, path, score + w + data.self_weights[v])
            path.pop()
            visited.remove(v)
            if stopped_by != "complete":
                return

    dfs(seed, {seed}, [seed], float(data.self_weights[seed]))
    return best_path, best_score, states_seen, stopped_by

def exact_bitmask_dp_path(seed: int, data: BackboneData) -> Tuple[List[int], float, str]:
    n = len(data.excitatory_nodes)
    seed_mask = 1 << seed
    dp = {(seed_mask, seed): float(data.self_weights[seed])}
    parent = {}
    best_key = (seed_mask, seed)
    best_score = float(data.self_weights[seed])

    for size in range(1, n + 1):
        current_items = [(k, v) for k, v in dp.items() if k[0].bit_count() == size]
        for (mask, last), score in current_items:
            if score > best_score or (
                abs(score - best_score) <= EPS
                and mask.bit_count() > best_key[0].bit_count()
            ):
                best_score = score
                best_key = (mask, last)
            for nxt, w in data.adjacency[last]:
                if mask & (1 << nxt):
                    continue
                new_mask = mask | (1 << nxt)
                new_key = (new_mask, nxt)
                new_score = score + w + data.self_weights[nxt]
                if new_score > dp.get(new_key, -math.inf):
                    dp[new_key] = new_score
                    parent[new_key] = (mask, last)

    key = best_key
    rev = [key[1]]
    while key in parent:
        key = parent[key]
        rev.append(key[1])
    return list(reversed(rev)), best_score, "exact"

def beam_dp_path(
    seed: int,
    data: BackboneData,
    beam_width: int = 5_000,
) -> Tuple[List[int], float, str]:
    n = len(data.excitatory_nodes)
    start_state = (1 << seed, seed)
    states = {start_state: (float(data.self_weights[seed]), [seed])}
    best_path = [seed]
    best_score = float(data.self_weights[seed])

    for _ in range(n - 1):
        new_states = dict(states)
        for (mask, last), (score, path) in states.items():
            if score > best_score or (
                abs(score - best_score) <= EPS and len(path) > len(best_path)
            ):
                best_score, best_path = score, path
            for nxt, w in data.adjacency[last]:
                if mask & (1 << nxt):
                    continue
                new_mask = mask | (1 << nxt)
                new_key = (new_mask, nxt)
                new_score = score + w + data.self_weights[nxt]
                old = new_states.get(new_key)
                if old is None or new_score > old[0]:
                    new_states[new_key] = (new_score, path + [nxt])
        if len(new_states) > beam_width:
            ranked = sorted(
                new_states.items(),
                key=lambda kv: (kv[1][0], len(kv[1][1])),
                reverse=True,
            )[:beam_width]
            new_states = dict(ranked)
        if new_states == states:
            break
        states = new_states

    for (_, _), (score, path) in states.items():
        if score > best_score or (
            abs(score - best_score) <= EPS and len(path) > len(best_path)
        ):
            best_score, best_path = score, path
    return best_path, best_score, f"beam_width_{beam_width}"

def beam_path_plus_local(
    seed: int,
    data: BackboneData,
    beam_width: int = 5_000,
    max_local_passes: int = 100,
) -> Tuple[List[int], float, str]:
    """Beam DP path followed by best-improving local node insertions.

    The beam stage finds a strong simple path from the seed. The local stage then
    tries to insert currently unused nodes into any valid position when doing so
    increases the summed path score. The procedure is heuristic: it improves the
    beam incumbent but does not certify global optimality.
    """
    path, _, mode = beam_dp_path(seed, data, beam_width=beam_width)
    path = list(path)
    n = len(data.excitatory_nodes)

    for _ in range(max_local_passes):
        used = set(path)
        best_gain = EPS
        best_insert = None

        for node in range(n):
            if node in used:
                continue
            self_gain = float(data.self_weights[node])
            for pos in range(len(path)):
                prev = path[pos]
                prev_to_node = float(data.transition_weights[prev, node])
                if prev_to_node == 0:
                    continue
                if pos == len(path) - 1:
                    gain = prev_to_node + self_gain
                else:
                    nxt = path[pos + 1]
                    node_to_next = float(data.transition_weights[node, nxt])
                    if node_to_next == 0:
                        continue
                    gain = (
                        prev_to_node
                        + node_to_next
                        + self_gain
                        - float(data.transition_weights[prev, nxt])
                    )
                if gain > best_gain:
                    best_gain = gain
                    best_insert = (pos + 1, node)

        if best_insert is None:
            break
        insert_at, node = best_insert
        path.insert(insert_at, node)

    return (
        path,
        total_score(path, data.transition_weights, data.self_weights),
        f"{mode}_plus_local_insert",
    )

def _solver_status(problem) -> Tuple[str, bool]:
    """Return (reported_status, proven_optimal) for a solved PuLP problem.

    ``pulp.LpStatus[problem.status]`` reports "Optimal" both when CBC proves
    optimality and when it stops on the time limit with an incumbent, so it cannot
    be used as a certificate. ``problem.sol_status`` distinguishes the two:
    ``LpSolutionOptimal`` (proven) versus ``LpSolutionIntegerFeasible`` (a feasible
    solution only). Any gap reported against a non-proven incumbent is a gap to that
    incumbent, not to the optimum, and can be negative.
    """
    import pulp

    solution_status = getattr(problem, "sol_status", None)
    if solution_status is None:  # older PuLP without sol_status
        return pulp.LpStatus.get(problem.status, str(problem.status)), False
    label = pulp.LpSolution.get(solution_status, str(solution_status))
    return label, solution_status == pulp.LpSolutionOptimal

def milp_subtour_elimination_path(
    seed: int,
    data: BackboneData,
    time_limit: Optional[float] = 30.0,
    msg: bool = False,
) -> Tuple[List[int], float, str, float]:
    try:
        import pulp
    except ImportError as exc:
        raise ImportError(
            "PuLP is required for MILP backbone search. Install it with "
            "`python -m pip install pulp`."
        ) from exc

    n = len(data.excitatory_nodes)
    edges = [
        (i, j, float(data.transition_weights[i, j]))
        for i in range(n)
        for j in range(n)
        if i != j and data.transition_weights[i, j] > EPS
    ]
    incoming = {i: [] for i in range(n)}
    outgoing = {i: [] for i in range(n)}
    for i, j, _ in edges:
        outgoing[i].append((i, j))
        incoming[j].append((i, j))

    problem = pulp.LpProblem("max_weight_simple_directed_path", pulp.LpMaximize)
    x = {
        (i, j): pulp.LpVariable(f"x_{i}_{j}", lowBound=0, upBound=1, cat="Binary")
        for i, j, _ in edges
    }
    y = {
        i: pulp.LpVariable(f"y_{i}", lowBound=0, upBound=1, cat="Binary")
        for i in range(n)
    }
    order = {
        i: pulp.LpVariable(f"u_{i}", lowBound=0, upBound=n - 1, cat="Continuous")
        for i in range(n)
    }

    problem += (
        pulp.lpSum(w * x[(i, j)] for i, j, w in edges)
        + pulp.lpSum(float(data.self_weights[i]) * y[i] for i in range(n))
    )

    problem += y[seed] == 1
    problem += pulp.lpSum(x[e] for e in incoming[seed]) == 0
    problem += order[seed] == 0

    for i in range(n):
        problem += pulp.lpSum(x[e] for e in outgoing[i]) <= y[i]
        if i == seed:
            continue
        problem += pulp.lpSum(x[e] for e in incoming[i]) == y[i]
        problem += order[i] >= y[i]
        problem += order[i] <= (n - 1) * y[i]

    big_m = n
    for i, j, _ in edges:
        problem += order[j] >= order[i] + 1 - big_m * (1 - x[(i, j)])

    solver = pulp.PULP_CBC_CMD(msg=msg, timeLimit=time_limit)
    problem.solve(solver)

    status, proven_optimal = _solver_status(problem)
    selected_edges = {
        i: j
        for (i, j), var in x.items()
        if var.value() is not None and var.value() > 0.5
    }

    path = [seed]
    visited = {seed}
    while path[-1] in selected_edges:
        nxt = selected_edges[path[-1]]
        if nxt in visited:
            raise ValueError("MILP returned a cycle despite subtour constraints.")
        path.append(nxt)
        visited.add(nxt)

    objective = float(pulp.value(problem.objective) or 0.0)
    return (
        path,
        total_score(path, data.transition_weights, data.self_weights),
        status,
        objective,
        proven_optimal,
    )

def maximum_weight_asymmetric_hamiltonian_path(
    seed: int,
    data: BackboneData,
    time_limit: Optional[float] = 30.0,
    msg: bool = False,
) -> Tuple[List[int], float, str, float]:
    try:
        import pulp
    except ImportError as exc:
        raise ImportError(
            "PuLP is required for Hamiltonian path search. Install it with "
            "`python -m pip install pulp`."
        ) from exc

    n = len(data.excitatory_nodes)
    edges = [
        (i, j, float(data.transition_weights[i, j]))
        for i in range(n)
        for j in range(n)
        if i != j and data.transition_weights[i, j] > EPS
    ]
    incoming = {i: [] for i in range(n)}
    outgoing = {i: [] for i in range(n)}
    for i, j, _ in edges:
        outgoing[i].append((i, j))
        incoming[j].append((i, j))

    problem = pulp.LpProblem("max_weight_asymmetric_hamiltonian_path", pulp.LpMaximize)
    x = {
        (i, j): pulp.LpVariable(f"x_{i}_{j}", lowBound=0, upBound=1, cat="Binary")
        for i, j, _ in edges
    }
    order = {
        i: pulp.LpVariable(f"u_{i}", lowBound=0, upBound=n - 1, cat="Continuous")
        for i in range(n)
    }

    # Every node is visited exactly once, so the self-weight contribution is the
    # constant sum over all nodes. It is included so the reported objective matches
    # total_score, which counts self weights for every visited node.
    problem += pulp.lpSum(w * x[(i, j)] for i, j, w in edges) + float(
        data.self_weights.sum()
    )
    problem += pulp.lpSum(x[e] for e in incoming[seed]) == 0
    if n > 1:
        problem += pulp.lpSum(x[e] for e in outgoing[seed]) == 1
    problem += order[seed] == 0
    problem += pulp.lpSum(x[(i, j)] for i, j, _ in edges) == n - 1

    for i in range(n):
        problem += pulp.lpSum(x[e] for e in outgoing[i]) <= 1
        if i == seed:
            continue
        problem += pulp.lpSum(x[e] for e in incoming[i]) == 1
        problem += order[i] >= 1

    big_m = n
    for i, j, _ in edges:
        problem += order[j] >= order[i] + 1 - big_m * (1 - x[(i, j)])

    solver = pulp.PULP_CBC_CMD(msg=msg, timeLimit=time_limit)
    problem.solve(solver)

    status, proven_optimal = _solver_status(problem)
    selected_edges = {
        i: j
        for (i, j), var in x.items()
        if var.value() is not None and var.value() > 0.5
    }

    path = [seed]
    visited = {seed}
    while path[-1] in selected_edges:
        nxt = selected_edges[path[-1]]
        if nxt in visited:
            raise ValueError(
                "Hamiltonian MILP returned a cycle despite subtour constraints."
            )
        path.append(nxt)
        visited.add(nxt)

    objective = float(pulp.value(problem.objective) or 0.0)
    return (
        path,
        total_score(path, data.transition_weights, data.self_weights),
        status,
        objective,
        proven_optimal,
    )

def run_all_methods(
    data: BackboneData,
    bb_time_limit_per_seed: float = 0.25,
    bb_node_limit_per_seed: int = 50_000,
    exact_dp_max_e_nodes: int = 22,
    beam_width: int = 5_000,
    milp_time_limit_per_seed: Optional[float] = 30.0,
    hamiltonian_time_limit_per_seed: Optional[float] = 30.0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    n = len(data.excitatory_nodes)
    results = []
    edges = []

    for seed in range(n):
        path = greedy_path(seed, data)
        method = "greedy_tree_path"
        results.append(path_to_records(seed, method, path, data))
        edges.extend(edges_from_path(seed, method, path, data))

    mst_edges = maximum_spanning_tree_edges(data.transition_weights)
    tree_adj = build_tree_adjacency(n, mst_edges)
    for seed in range(n):
        path = best_mst_path_from_seed(seed, tree_adj, data)
        results.append(path_to_records(seed, "maximum_spanning_tree", path, data))
        edges.extend(edges_from_path(seed, "maximum_spanning_tree", path, data))

    for seed in range(n):
        path, _, states, status = branch_bound_path(
            seed,
            data,
            time_limit=bb_time_limit_per_seed,
            node_limit=bb_node_limit_per_seed,
        )
        results.append(
            path_to_records(
                seed,
                "branch_and_bound",
                path,
                data,
                {"bb_states_seen": states, "bb_status": status},
            )
        )
        edges.extend(edges_from_path(seed, "branch_and_bound", path, data))

    for seed in range(n):
        if n <= exact_dp_max_e_nodes:
            path, _, mode = exact_bitmask_dp_path(seed, data)
        else:
            path, _, mode = beam_dp_path(seed, data, beam_width=beam_width)
        results.append(
            path_to_records(seed, "dynamic_programming", path, data, {"dp_mode": mode})
        )
        edges.extend(edges_from_path(seed, "dynamic_programming", path, data))

    for seed in range(n):
        path, _, mode = beam_path_plus_local(seed, data, beam_width=beam_width)
        results.append(
            path_to_records(
                seed,
                "beam_path_plus_local",
                path,
                data,
                {"beam_local_mode": mode},
            )
        )
        edges.extend(edges_from_path(seed, "beam_path_plus_local", path, data))

    for seed in range(n):
        path, _, status, objective, proven_optimal = milp_subtour_elimination_path(
            seed,
            data,
            time_limit=milp_time_limit_per_seed,
        )
        results.append(
            path_to_records(
                seed,
                "milp_subtour_elimination",
                path,
                data,
                {
                    "milp_status": status,
                    "milp_objective": objective,
                    "milp_proven_optimal": proven_optimal,
                },
            )
        )
        edges.extend(edges_from_path(seed, "milp_subtour_elimination", path, data))

    for seed in range(n):
        (
            path,
            _,
            status,
            objective,
            proven_optimal,
        ) = maximum_weight_asymmetric_hamiltonian_path(
            seed,
            data,
            time_limit=hamiltonian_time_limit_per_seed,
        )
        results.append(
            path_to_records(
                seed,
                "maximum_weight_asymmetric_hamiltonian_path",
                path,
                data,
                {
                    "hamiltonian_status": status,
                    "hamiltonian_objective": objective,
                    "hamiltonian_proven_optimal": proven_optimal,
                },
            )
        )
        edges.extend(
            edges_from_path(
                seed,
                "maximum_weight_asymmetric_hamiltonian_path",
                path,
                data,
            )
        )

    return pd.DataFrame(results), pd.DataFrame(edges)

def build_wide_comparison(comparison: pd.DataFrame) -> pd.DataFrame:
    values = [
        "length_edges",
        "n_nodes_visited",
        "transition_weight_sum",
        "summed_weight",
        "terminus",
    ]
    for optional in ["self_weight_sum", "n_self_connections_included"]:
        if optional in comparison.columns:
            values.append(optional)
    wide = comparison.pivot_table(
        index="seed",
        columns="method",
        values=values,
        aggfunc="first",
    )
    wide.columns = [f"{metric}__{method}" for metric, method in wide.columns]
    return wide.reset_index()

def summarize_methods(comparison: pd.DataFrame) -> pd.DataFrame:
    aggregations = {
        "n_seeds": ("seed", "nunique"),
        "mean_length": ("length_edges", "mean"),
        "median_length": ("length_edges", "median"),
        "mean_transition_weight": ("transition_weight_sum", "mean"),
        "mean_summed_weight": ("summed_weight", "mean"),
        "median_summed_weight": ("summed_weight", "median"),
        "max_summed_weight": ("summed_weight", "max"),
        "n_unique_termini": ("terminus", "nunique"),
    }
    if "self_weight_sum" in comparison.columns:
        aggregations["mean_self_weight"] = ("self_weight_sum", "mean")
    if "n_self_connections_included" in comparison.columns:
        aggregations["mean_self_connections_included"] = (
            "n_self_connections_included",
            "mean",
        )
    summary = (
        comparison.groupby("method", dropna=False)
        .agg(**aggregations)
        .reset_index()
    )

    # Make the table self-describing. Not every method optimizes summed_weight, so
    # ranking the whole table on that column would misrepresent the ones that do not.
    objective = {
        "greedy_tree_path": "max-weight simple path (local heuristic)",
        "maximum_spanning_tree": "undirected high-weight skeleton, then best path in it",
        "branch_and_bound": "max-weight simple path (exact if bb_status == complete)",
        "dynamic_programming": "max-weight simple path (exact only if dp_mode == exact)",
        "beam_path_plus_local": "beam-limited max-weight path plus local insertions",
        "milp_subtour_elimination": "max-weight simple path (exact if milp_proven_optimal)",
        "maximum_weight_asymmetric_hamiltonian_path": "max-weight path visiting every node once",
        "weighted_random_walk_ensemble": "best of N weight-proportional sampled paths",
        "boltzmann_path_sampling": "best of N softmax-sampled paths",
        "monte_carlo_tree_search": "best path found by UCT search",
        "feedback_arc_ordering": "max forward-edge weight over a GLOBAL ORDERING; "
        "per-seed path is the exact best forward path and is NOT comparable on summed_weight",
    }
    summary.insert(1, "objective", summary["method"].map(objective).fillna(""))
    summary.insert(
        2,
        "comparable_on_summed_weight",
        ~summary["method"].isin(["feedback_arc_ordering"]),
    )
    return summary

def build_disagreement_table(comparison: pd.DataFrame) -> pd.DataFrame:
    bb = comparison[comparison["method"] == "branch_and_bound"].set_index("seed")
    dp = comparison[comparison["method"] == "dynamic_programming"].set_index("seed")
    disagreement = pd.DataFrame(
        {
            "bb_weight": bb["summed_weight"],
            "dp_weight": dp["summed_weight"],
            "bb_length": bb["length_edges"],
            "dp_length": dp["length_edges"],
            "bb_terminus": bb["terminus"],
            "dp_terminus": dp["terminus"],
        }
    )
    disagreement["weight_difference_dp_minus_bb"] = (
        disagreement["dp_weight"] - disagreement["bb_weight"]
    )
    return disagreement[
        disagreement["weight_difference_dp_minus_bb"].abs() > 1e-9
    ]

def build_milp_benchmark_table(comparison: pd.DataFrame) -> pd.DataFrame:
    """Compare each method against the MILP result for the same seed.

    The gap column is named ``weight_gap_to_milp_incumbent`` deliberately. CBC
    reports "Optimal" through ``pulp.LpStatus`` even when it stopped on the time
    limit, so the MILP value is only a certified optimum when
    ``milp_proven_optimal`` is True. Where it is False the gap is measured against
    an incumbent and can legitimately be negative, because another method may have
    found a better feasible path than the MILP's incumbent.
    """
    if "milp_subtour_elimination" not in set(comparison["method"]):
        return pd.DataFrame()

    milp = comparison[comparison["method"] == "milp_subtour_elimination"].set_index("seed")
    rows = []
    for _, row in comparison.iterrows():
        if row["method"] == "milp_subtour_elimination":
            continue
        seed = row["seed"]
        if seed not in milp.index:
            continue
        milp_row = milp.loc[seed]
        proven = bool(milp_row.get("milp_proven_optimal", False))
        gap = milp_row["summed_weight"] - row["summed_weight"]
        rows.append(
            {
                "seed": seed,
                "method": row["method"],
                "method_summed_weight": row["summed_weight"],
                "milp_summed_weight": milp_row["summed_weight"],
                "weight_gap_to_milp_incumbent": gap,
                "milp_proven_optimal": proven,
                "gap_is_certified": proven,
                "method_length_edges": row["length_edges"],
                "milp_length_edges": milp_row["length_edges"],
                "method_terminus": row["terminus"],
                "milp_terminus": milp_row["terminus"],
                "milp_status": milp_row.get("milp_status", ""),
            }
        )
    if not rows:
        return pd.DataFrame()
    table = pd.DataFrame(rows).sort_values(["seed", "method"]).reset_index(drop=True)

    negative_uncertified = table[
        (table["weight_gap_to_milp_incumbent"] < -1e-9) & (~table["gap_is_certified"])
    ]
    if not negative_uncertified.empty:
        seeds = sorted(set(negative_uncertified["seed"]))
        print(
            f"NOTE: {len(negative_uncertified)} negative gap(s) against unproven MILP "
            f"incumbents, for seed(s): {seeds}. Raise the MILP time limit to close them."
        )
    negative_certified = table[
        (table["weight_gap_to_milp_incumbent"] < -1e-9) & (table["gap_is_certified"])
    ]
    if not negative_certified.empty:  # pragma: no cover - indicates a formulation bug
        raise ValueError(
            "A method beat a PROVEN-optimal MILP solution; the MILP formulation or "
            f"the scoring is wrong. Offending rows:\n{negative_certified}"
        )
    return table

def write_setup_outputs(data: BackboneData, outdir: Path) -> None:
    outdir.mkdir(exist_ok=True)
    data.node_sign_summary.to_csv(outdir / "node_sign_summary.csv", index=False)
    pd.Series(data.excitatory_nodes, name="E_node").to_csv(
        outdir / "excitatory_nodes_used.csv", index=False
    )
    if data.include_self_connections:
        data.self_table.to_csv(outdir / "self_connections_used.csv", index=False)

def write_comparison_outputs(
    comparison: pd.DataFrame,
    edge_table: pd.DataFrame,
    outdir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    outdir.mkdir(exist_ok=True)
    wide = build_wide_comparison(comparison)
    method_summary = summarize_methods(comparison)
    disagreement = build_disagreement_table(comparison)
    milp_benchmark = build_milp_benchmark_table(comparison)

    comparison.to_csv(outdir / "method_comparison_long.csv", index=False)
    wide.to_csv(outdir / "method_comparison_wide.csv", index=False)
    edge_table.to_csv(outdir / "all_methods_edges.csv", index=False)
    method_summary.to_csv(outdir / "method_summary.csv", index=False)
    disagreement.to_csv(outdir / "bb_dp_disagreements.csv")
    if not milp_benchmark.empty:
        milp_benchmark.to_csv(outdir / "milp_benchmark_gaps.csv", index=False)

    return wide, method_summary

def gain_aware_refinement(
    order: List[int],
    weights: np.ndarray,
    max_passes: int = 50,
) -> Tuple[List[int], int]:
    """Best-position reinsertion until no single move improves forward weight.

    Moving a node left past a node ``u`` flips the pair from (u before v) to
    (v before u), changing forward weight by ``W[v,u] - W[u,v]``. Scanning the
    cumulative sum of those deltas in both directions gives the best reinsertion
    position for one node in O(n); a full pass is O(n^2).
    """
    order = list(order)
    n = len(order)
    if n < 3:
        return order, 0

    passes = 0
    for _ in range(max_passes):
        passes += 1
        improved = False
        for position in range(n):
            node = order[position]

            # Gains from moving the node left across order[j] for j = position-1 .. 0
            running = 0.0
            best_gain = 0.0
            best_target = position
            for j in range(position - 1, -1, -1):
                other = order[j]
                running += float(weights[node, other]) - float(weights[other, node])
                if running > best_gain + EPS:
                    best_gain = running
                    best_target = j

            # Gains from moving the node right across order[j] for j = position+1 .. n-1
            running = 0.0
            for j in range(position + 1, n):
                other = order[j]
                running += float(weights[other, node]) - float(weights[node, other])
                if running > best_gain + EPS:
                    best_gain = running
                    best_target = j

            if best_target != position:
                order.pop(position)
                order.insert(best_target, node)
                improved = True
        if not improved:
            break

    return order, passes

def longest_forward_path_from_seed(
    seed: int,
    order: Sequence[int],
    data: BackboneData,
    eps: float = EPS,
) -> Tuple[List[int], float]:
    """Exact maximum-weight simple path from ``seed`` using only forward edges.

    Forward edges under a fixed ordering form a DAG, so a single sweep in ordering
    order solves this exactly. Unlike the branch-and-bound and beam-DP methods this
    carries a genuine optimality guarantee, conditional on the ordering.
    """
    weights = data.transition_weights
    n = weights.shape[0]
    rank = np.empty(n, dtype=int)
    for position, node in enumerate(order):
        rank[node] = position

    best = np.full(n, -math.inf)
    predecessor = np.full(n, -1, dtype=int)
    best[seed] = float(data.self_weights[seed])

    for node in order:
        if best[node] == -math.inf:
            continue
        for target, weight in data.adjacency[node]:
            if rank[target] <= rank[node]:
                continue
            candidate = best[node] + weight + float(data.self_weights[target])
            if candidate > best[target] + eps:
                best[target] = candidate
                predecessor[target] = node

    terminal = int(np.argmax(np.where(np.isfinite(best), best, -math.inf)))
    path = [terminal]
    while predecessor[path[-1]] != -1:
        path.append(int(predecessor[path[-1]]))
    path.reverse()
    return path, float(best[terminal])

"""Signed, full-node adapters. All input values and labels are preserved."""
from types import SimpleNamespace
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
import networkx as nx

def prepare_full_matrix_data(input_csv, eps=EPS):
    matrix = load_matrix(input_csv)
    if not np.isfinite(matrix.to_numpy()).all():
        raise ValueError('The matrix must contain finite numeric weights.')
    labels = list(matrix.index)
    weights = matrix.to_numpy().copy()  # Signed values AND diagonal remain unchanged.
    summary = pd.DataFrame({'node':labels,
        'n_positive_outgoing':(weights>0).sum(1),
        'n_negative_outgoing':(weights<0).sum(1)})
    adjacency = {i: sorted([(j,float(weights[i,j])) for j in range(len(labels))
                           if j != i and weights[i,j] != 0], key=lambda x:x[1],reverse=True)
                 for i in range(len(labels))}
    # Legacy field names are compatibility aliases; both contain ALL types/signs.
    return BackboneData(matrix, labels, labels, matrix.copy(), weights,
        np.zeros(len(labels)), False, adjacency, summary,
        pd.DataFrame({'node':labels,'raw_diagonal_coupling':np.diag(weights)}))

def write_setup_outputs(data, outdir):
    outdir.mkdir(exist_ok=True)
    data.full_matrix.to_csv(outdir/'input_matrix_unchanged.csv')
    pd.Series(data.labels,name='node').to_csv(outdir/'all_nodes_used.csv',index=False)
    data.node_sign_summary.to_csv(outdir/'node_sign_summary.csv',index=False)
    data.self_table.to_csv(outdir/'diagonal_couplings.csv',index=False)

def maximum_spanning_tree_edges(transition_weights, eps=EPS):
    n=len(transition_weights); pairs=[]
    for i in range(n):
        for j in range(i+1,n):
            present=[float(v) for v in [transition_weights[i,j],transition_weights[j,i]] if v != 0]
            if present:pairs.append((max(present),i,j))
    dsu=DSU(n); edges=[]
    for w,i,j in sorted(pairs,reverse=True):
        if dsu.union(i,j):edges.append((i,j,w))
        if len(edges)==n-1:break
    return edges

def best_mst_path_from_seed(seed, tree_adj, data):
    best=[seed]; best_score=0.; stack=[(seed,-1,[seed],0.)]
    while stack:
        node,parent,path,score=stack.pop()
        if score>best_score+EPS or (abs(score-best_score)<=EPS and len(path)>len(best)):
            best,best_score=path,score
        for child,_ in tree_adj[node]:
            if child != parent and data.transition_weights[node,child] != 0:
                stack.append((child,node,path+[child],score+data.transition_weights[node,child]))
    return best

_beam_cache={}
_beam_cache_data=None
_signed_beam_uncached=beam_dp_path
def beam_dp_path(seed,data,beam_width=500):
    global _beam_cache_data
    if _beam_cache_data is not data:
        _beam_cache.clear(); _beam_cache_data=data
    key=(seed,beam_width)
    if key not in _beam_cache:_beam_cache[key]=_signed_beam_uncached(seed,data,beam_width)
    p,s,m=_beam_cache[key]
    return list(p),s,m

def _signed_milp(seed,data,time_limit,hamiltonian=False):
    n=len(data.labels)
    es=[(i,j,float(w)) for i in range(n) for j,w in data.adjacency[i]]
    m=len(es); size=m+2*n
    rr=[];cc=[];vv=[];low=[];high=[]
    def add(terms,lo=-np.inf,hi=np.inf):
        row=len(low)
        for col,value in terms:rr.append(row);cc.append(col);vv.append(value)
        low.append(lo);high.append(hi)
    incoming={i:[] for i in range(n)};outgoing={i:[] for i in range(n)}
    for k,(a,b,w) in enumerate(es):outgoing[a].append(k);incoming[b].append(k)
    for i in range(n):
        add([(k,1) for k in outgoing[i]]+[(m+i,-1)],hi=0)
        if i==seed:add([(k,1) for k in incoming[i]],0,0)
        else:add([(k,1) for k in incoming[i]]+[(m+i,-1)],0,0)
    for k,(a,b,_) in enumerate(es):
        add([(m+n+b,1),(m+n+a,-1),(k,-n)],1-n,np.inf)
    lb=np.zeros(size);ub=np.ones(size);ub[m+n:]=n-1
    lb[m+seed]=ub[m+seed]=1;ub[m+n+seed]=0
    if hamiltonian:lb[m:m+n]=1
    objective=np.zeros(size);objective[:m]=[-w for _,_,w in es]
    integrality=np.zeros(size);integrality[:m+n]=1
    constraints=LinearConstraint(coo_matrix((vv,(rr,cc)),shape=(len(low),size)).tocsc(),low,high)
    result=milp(objective,integrality=integrality,bounds=Bounds(lb,ub),constraints=constraints,
        options={'time_limit':float(time_limit),'mip_rel_gap':0.0})
    valid=result.x is not None and np.max(abs(result.x[:m+n]-np.round(result.x[:m+n])))<1e-5
    path=[]
    if valid:
        selected={a:b for k,(a,b,_) in enumerate(es) if result.x[k]>.5}
        path=[seed]
        while path[-1] in selected:
            nxt=selected[path[-1]]
            if nxt in path:valid=False;break
            path.append(nxt)
        valid=valid and len(selected)==len(path)-1
        if hamiltonian:valid=valid and len(path)==n
    if not valid:path=[]
    proven=result.status==0 and valid
    status=('Optimal solution certified' if proven else
            'Feasible incumbent; '+str(result.message) if valid else
            'No feasible incumbent; '+str(result.message))
    score=total_score(path,data.transition_weights,data.self_weights)
    return path,score,status,score,proven

def milp_subtour_elimination_path(seed,data,time_limit=2.,msg=False):
    return _signed_milp(seed,data,time_limit,False)

def maximum_weight_asymmetric_hamiltonian_path(seed,data,time_limit=2.,msg=False):
    return _signed_milp(seed,data,time_limit,True)

def ordering_metrics(order,weights,eps=EPS):
    rank=np.empty(len(order),dtype=int);rank[order]=np.arange(len(order))
    a,b=np.nonzero(weights);keep=a!=b;a,b=a[keep],b[keep]
    values=weights[a,b];forward=rank[a]<rank[b];den=float(abs(values).sum())
    fw=float(values[forward].sum());bw=float(values[~forward].sum())
    return {'n_edges':len(values),'n_forward_edges':int(forward.sum()),
        'n_feedback_edges':int((~forward).sum()),'forward_weight':fw,'feedback_weight':bw,
        'total_weight':float(values.sum()),'total_abs_weight':den,
        'forward_weight_fraction':fw/den if den else np.nan,
        'forward_abs_weight_fraction':float(abs(values[forward]).sum())/den if den else np.nan}

def feedback_arc_ordering(data,n_restarts=50,random_seed=2026,max_refinement_passes=50,**kwargs):
    # Signed objective: do NOT use positive-only SCC decomposition or magnitudes.
    w=data.transition_weights;rng=np.random.default_rng(random_seed)
    initial=np.argsort(-(w.sum(1)-w.sum(0))).tolist()
    candidates=[initial]+[rng.permutation(len(w)).tolist() for _ in range(n_restarts)]
    best=None;best_score=-np.inf;passes=0
    for candidate in candidates:
        order,p=gain_aware_refinement(candidate,w,max_passes=max_refinement_passes)
        score=sum(w[a,b] for i,a in enumerate(order) for b in order[i+1:])
        if score>best_score:best,best_score,passes=order,score,p
    graph=nx.DiGraph();graph.add_nodes_from(range(len(w)))
    graph.add_edges_from((i,j) for i in range(len(w)) for j,_ in data.adjacency[i])
    class Result:
        def position_table(self):
            return pd.DataFrame({'position':range(len(self.order)),
                'node':[self.labels[i] for i in self.order],'node_index':self.order})
    result=Result();result.order=best;result.labels=data.labels
    result.metrics=ordering_metrics(best,w);result.refinement_passes=passes
    result.scc_sizes=[len(s) for s in nx.strongly_connected_components(graph)]
    return result

def ordering_edge_table(result,data,eps=EPS):
    rank={a:i for i,a in enumerate(result.order)};rows=[]
    for a in range(len(data.labels)):
        for b,w in data.adjacency[a]:
            rows.append({'sender':data.labels[a],'receiver':data.labels[b],'weight':w,
                'displacement':rank[b]-rank[a],'direction':'forward' if rank[b]>rank[a] else 'feedback'})
    return pd.DataFrame(rows).sort_values('weight',ascending=False).reset_index(drop=True)

def permutation_null_forward_fraction(weights,observed_fraction,n_null=2000,random_seed=2026,**kwargs):
    rng=np.random.default_rng(random_seed)
    v=np.array([ordering_metrics(rng.permutation(len(weights)).tolist(),weights)['forward_weight_fraction'] for _ in range(n_null)])
    return {'null_n':n_null,'null_mean_forward_fraction':v.mean(),'null_sd_forward_fraction':v.std(ddof=1),
        'empirical_p_forward_fraction':(1+int((v>=observed_fraction).sum()))/(1+n_null)}

def ordering_path_records(result,data,method='feedback_arc_ordering'):
    rows=[];edges=[]
    for seed in range(len(data.labels)):
        p,s=longest_forward_path_from_seed(seed,result.order,data)
        rows.append(path_to_records(seed,method,p,data,{'ordering_exact_within_ordering':True,
            'ordering_forward_weight_fraction':result.metrics['forward_weight_fraction'],
            'seed_position':result.order.index(seed)}))
        edges.extend(edges_from_path(seed,method,p,data))
    return rows,edges

_original_write_comparison_outputs = write_comparison_outputs
def write_comparison_outputs(comparison,edge_table,outdir):
    valid=comparison[comparison.n_nodes_visited.gt(0)].copy()
    wide,summary=_original_write_comparison_outputs(valid,edge_table,outdir)
    comparison.to_csv(outdir/"method_comparison_long.csv",index=False)
    counts=comparison.assign(no_feasible_incumbent=comparison.n_nodes_visited.eq(0)).groupby('method').no_feasible_incumbent.sum()
    summary['n_no_feasible_incumbent']=summary.method.map(counts).fillna(0).astype(int)
    summary.to_csv(outdir/"method_summary.csv",index=False)
    return wide,summary

_original_benchmark=build_milp_benchmark_table
def build_milp_benchmark_table(comparison):
    return _original_benchmark(comparison[comparison.n_nodes_visited.gt(0)])


def absolute_weight_maxst_path(seed, data, tree_adj=None):
    """Maximum-absolute-weight terminal directed path in an absolute MaxST.

    Build the undirected skeleton using max(abs(w_ij), abs(w_ji)) over
    existing directions, then respect the original directed edge existence.
    Explore every branch from seed to a terminal endpoint. Do not return a
    nonterminal prefix merely because the next signed edge is negative.
    Original signed matrix values are never modified. Self loops are excluded.
    """
    weights = data.transition_weights
    if tree_adj is None:
        tree_adj = build_tree_adjacency(
            len(data.labels), maximum_spanning_tree_edges(np.abs(weights))
        )
    best_path = None
    best_absolute = -np.inf
    stack = [([seed], 0.0)]
    while stack:
        path, absolute_score = stack.pop()
        node = path[-1]
        eligible = [j for j, _ in tree_adj[node]
                    if j not in path and weights[node, j] != 0]
        if eligible:
            for target in eligible:
                stack.append((path + [target], absolute_score + abs(float(weights[node, target]))))
        elif (absolute_score > best_absolute or
              (absolute_score == best_absolute and
               (best_path is None or len(path) > len(best_path)))):
            best_path, best_absolute = path, absolute_score
    endpoint = best_path[-1]
    directed_targets = [j for j, _ in tree_adj[endpoint] if weights[endpoint, j] != 0]
    reason = ("All nodes visited" if len(best_path) == len(data.labels) else
              "No outgoing directed edges in the absolute-weight tree" if not directed_targets else
              "All outgoing targets in the absolute-weight tree already visited")
    return {
        "path_indices": best_path,
        "absolute_weight_sum": float(best_absolute),
        "signed_weight_sum": float(sum(weights[a, b] for a, b in zip(best_path, best_path[1:]))),
        "stop_reason": reason,
        "search_status": "Completed exhaustive branch search within the absolute-weight tree; not a full-graph optimality certificate",
    }
