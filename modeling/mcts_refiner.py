"""Parallel multi-step local MCTS with greedy global coordination.

Search accepts observations and a hard initial graph, never structural labels.
Each unordered pair belongs to one window and one persistent agent ID.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from itertools import combinations
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from modeling.dynamics_discrete_markov import SharedDiscreteMarkovGCN
from modeling.multiscale_initializer import build_full_coverage_windows


Edge = tuple[int, int]
OPERATIONS = ("ADD", "REMOVE", "REPLACE")


def validate_adjacency(adjacency: torch.Tensor) -> None:
    if (adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]
            or not torch.equal(adjacency, adjacency.T)
            or bool(adjacency.diagonal().any())
            or not bool(((adjacency == 0) | (adjacency == 1)).all())):
        raise ValueError("expected a symmetric binary square adjacency with zero diagonal")


def initial_adjacency(logits: torch.Tensor, threshold: float) -> torch.Tensor:
    if not 0 <= threshold <= 1 or not bool(torch.isfinite(logits).all()):
        raise ValueError("finite logits and threshold in [0, 1] required")
    adjacency = (torch.sigmoid((logits + logits.T) / 2) >= threshold).float()
    adjacency.fill_diagonal_(0)
    validate_adjacency(adjacency)
    return adjacency


def cpu_snapshot(adjacency: torch.Tensor) -> np.ndarray:
    """One bulk transfer; callers share this array read only within a round."""
    values = adjacency.detach().to(device="cpu", dtype=torch.uint8).numpy()
    values.setflags(write=False)
    return values


def objective(loss: float, mean_degree: float, lambda_sparse: float) -> float:
    value = loss + lambda_sparse * mean_degree
    if not math.isfinite(value):
        raise ValueError("dynamics objective must be finite")
    return value


@dataclass(frozen=True)
class Edit:
    operation: str
    old: Edge | None = None
    new: Edge | None = None

    def __post_init__(self):
        expected = {"ADD": (False, True), "REMOVE": (True, False), "REPLACE": (True, True)}
        if expected.get(self.operation) != (self.old is not None, self.new is not None):
            raise ValueError("invalid edit operation/endpoints")
        for edge in (self.old, self.new):
            if edge is not None and (len(edge) != 2 or not 0 <= edge[0] < edge[1]):
                raise ValueError("edges must be ordered distinct nonnegative node pairs")
        if self.old is not None and self.old == self.new:
            raise ValueError("replacement must change the edge")


def edge_changes(cpu_adjacency, edits, window=None, owned_edges=None):
    """Canonical final (u,v,sign) changes; no full candidate graph is built.

    Untouched edges still have their snapshot state. Reject editing a pair
    twice, so legality can be checked entirely against the fixed CPU snapshot.
    Sorting makes different orders/pairings with the same final graph identical.
    """
    touched = set()
    changes = []
    window_nodes = None if window is None else frozenset(window)
    for edit in edits:
        for edge, required, sign in ((edit.old, 1, -1), (edit.new, 0, 1)):
            if edge is None:
                continue
            if edge in touched:
                raise ValueError("a complete plan cannot edit the same pair twice")
            if edge[1] >= len(cpu_adjacency) or (window_nodes is not None and not set(edge) <= window_nodes):
                raise ValueError("edit outside window or graph")
            if owned_edges is not None and edge not in owned_edges:
                raise ValueError("agent does not own this edge")
            if int(cpu_adjacency[edge[0], edge[1]]) != required:
                raise ValueError("edit conflicts with current structure")
            touched.add(edge)
            changes.append((*edge, sign))
    return tuple(sorted(changes))


def apply_edit(adjacency: torch.Tensor, edit: Edit, window=None,
               owned_edges: frozenset[Edge] | None = None,
               cpu_adjacency=None) -> torch.Tensor:
    return apply_plan(adjacency, (edit,), window, owned_edges, cpu_adjacency)


def apply_plan(adjacency, edits, window, owned_edges, cpu_adjacency=None):
    """Global evaluation only: validate on CPU, clone once for the whole plan."""
    base = cpu_snapshot(adjacency) if cpu_adjacency is None else cpu_adjacency
    changes = edge_changes(base, edits, window, owned_edges)
    if not changes:
        return adjacency
    candidate = adjacency.clone()
    rows = torch.tensor([u for u, _, _ in changes], device=adjacency.device)
    columns = torch.tensor([v for _, v, _ in changes], device=adjacency.device)
    values = adjacency.new_tensor([int(sign > 0) for _, _, sign in changes])
    candidate[rows, columns] = candidate[columns, rows] = values
    return candidate


def local_adjacency(cpu_adjacency, window, edits):
    """Only Top-K plan records retain a small window_size x window_size matrix."""
    local = cpu_adjacency[np.ix_(window, window)].copy()
    positions = {node: index for index, node in enumerate(window)}
    for edit in edits:
        for edge, value in ((edit.old, 0), (edit.new, 1)):
            if edge is not None:
                u, v = (positions[node] for node in edge)
                local[u, v] = local[v, u] = value
    local.setflags(write=False)
    return local


def split_query_rollouts(query: torch.Tensor, seed: int):
    """Split complete [R,N,T,1] trajectories, never individual transitions."""
    if query.ndim != 4 or query.shape[-1] != 1 or query.shape[2] < 2 or len(query) < 5:
        raise ValueError("at least five complete query rollouts required")
    indices = np.random.default_rng(seed).permutation(len(query))
    first, second = int(.6 * len(query)), int(.8 * len(query))
    ids = dict(zip(("search", "selection", "independent"),
                   (indices[:first], indices[first:second], indices[second:])))
    return {name: query[torch.as_tensor(part.copy(), device=query.device)] for name, part in ids.items()}, {
        name: part.tolist() for name, part in ids.items()}


@dataclass(frozen=True)
class PreparedScore:
    adjacency: torch.Tensor
    aggregate: torch.Tensor | None
    degree: torch.Tensor | None
    losses: torch.Tensor | None
    loss: float
    cpu_adjacency: np.ndarray
    degree_sum: int
    # An object retained in cache keys cannot be reused like a bare id(...).
    # Each round creates a fresh token, even if its baseline graph is unchanged.
    cache_identity: object = field(default_factory=object)
    payload: object | None = None

    @property
    def bce(self):
        """Existing GNN scorer API; generic search uses loss instead."""
        return self.loss

    @property
    def mean_degree(self):
        return self.degree_sum / len(self.cpu_adjacency)


class BudgetExhausted(Exception):
    pass


class IncrementalDynamicsScorer:
    """One-owner mutable cache around a shared, already frozen predictor.

    Encodings and PreparedScore tensors may be shared READ ONLY. Every worker
    has its own scorer, cache, counters and preassigned evaluation quota.
    Constructors never change model mode or parameters. Every BCE computation,
    including prepare/full_score, counts once; cache hits do not count.
    """
    @torch.no_grad()
    def __init__(self, model: SharedDiscreteMarkovGCN, query: torch.Tensor,
                 max_evaluations: int | None = None, encoded=None):
        if model.training or any(parameter.requires_grad for parameter in model.parameters()):
            raise ValueError("freeze the predictor and call eval() before creating scorers")
        self.model = model
        self.current = query[:, :, :-1].permute(0, 2, 1, 3).contiguous()
        self.targets = query[:, :, 1:, 0].permute(0, 2, 1).contiguous()
        self.encoded = model.node_encoder(self.current) if encoded is None else encoded
        self.max_evaluations = max_evaluations
        self.cache: dict[tuple[object, tuple[tuple[int, int, int], ...]], float] = {}
        self.requests = self.hits = self.evaluations = self.preparations = 0

    def _consume(self):
        if self.max_evaluations is not None and self.evaluations >= self.max_evaluations:
            raise BudgetExhausted
        self.evaluations += 1

    @torch.no_grad()
    def _losses(self, nodes, aggregate, degree):
        own = self.encoded[:, :, nodes]
        degrees = degree.view(1, 1, -1, 1).expand(*own.shape[:-1], 1)
        logits = self.model.output_mlp(torch.cat((own, aggregate, degrees), -1)).squeeze(-1)
        return F.binary_cross_entropy_with_logits(
            logits, self.targets[:, :, nodes], reduction="none"
        ).double().sum((0, 1))

    @torch.no_grad()
    def prepare(self, adjacency: torch.Tensor) -> PreparedScore:
        self._consume()
        aggregate = torch.einsum("ij,rtjh->rtih", adjacency, self.encoded)
        degree = adjacency.sum(1)
        losses = self._losses(list(range(len(adjacency))), aggregate, degree)
        bce = float(losses.sum() / self.targets.numel())
        self.preparations += 1
        cpu_adjacency = cpu_snapshot(adjacency)
        return PreparedScore(adjacency, aggregate, degree, losses, bce,
                             cpu_adjacency, int(cpu_adjacency.sum(dtype=np.int64)))

    @torch.no_grad()
    def full_score(self, adjacency: torch.Tensor) -> float:
        self._consume()
        logits = self.model(self.current, adjacency)
        return float(F.binary_cross_entropy_with_logits(logits, self.targets))

    @torch.no_grad()
    def score(self, parent: PreparedScore, candidate: torch.Tensor) -> float:
        """Full-candidate interface retained for callers outside local MCTS."""
        values = cpu_snapshot(candidate)
        delta = values.astype(np.int8) - parent.cpu_adjacency.astype(np.int8)
        rows, columns = np.nonzero(np.triu(delta, 1))
        changes = tuple((int(u), int(v), int(delta[u, v])) for u, v in zip(rows, columns))
        return self._score_changes(parent, changes)

    @torch.no_grad()
    def score_edits(self, parent: PreparedScore, edit_sequence) -> float:
        """Exact full-network BCE from sparse edits relative to ONE snapshot."""
        changes = edge_changes(parent.cpu_adjacency, edit_sequence)
        return self._score_changes(parent, changes)

    @torch.no_grad()
    def _score_changes(self, parent, changes):
        self.requests += 1
        key = (parent.cache_identity, changes)
        if key in self.cache:
            self.hits += 1
            return self.cache[key]
        if not changes:
            return parent.bce
        self._consume()
        affected = sorted({node for u, v, _ in changes for node in (u, v)})
        positions = {node: index for index, node in enumerate(affected)}
        nodes = torch.tensor(affected, dtype=torch.long, device=self.encoded.device)
        # index_select allocates only [R,T,affected_nodes,H], never [N,N].
        aggregate = parent.aggregate.index_select(2, nodes)
        degree_delta = [0] * len(affected)
        for u, v, sign in changes:
            # Both directed contributions of an undirected edit are required.
            # Canonical order also fixes floating-point accumulation order.
            aggregate[:, :, positions[u], :].add_(self.encoded[:, :, v, :], alpha=sign)
            aggregate[:, :, positions[v], :].add_(self.encoded[:, :, u, :], alpha=sign)
            degree_delta[positions[u]] += sign
            degree_delta[positions[v]] += sign
        degree = parent.degree.index_select(0, nodes) + parent.degree.new_tensor(degree_delta)
        losses = self._losses(nodes, aggregate, degree)
        # Keep the original GLOBAL denominator R*T*N and all unchanged losses.
        value = parent.bce + float(
            (losses - parent.losses.index_select(0, nodes)).sum() / self.targets.numel()
        )
        self.cache[key] = value
        return value


@dataclass
class SearchConfig:
    window_size: int = 20
    num_agents: int = 4
    top_k_plans: int = 5
    mcts_simulations: int = 64
    max_edit_depth: int = 3
    patience: int = 20
    max_evaluations: int = 20000
    lambda_sparse: float | None = None
    exploration: float = 1.0
    widening: float = 1.5
    replacement_candidates: int = 2
    seed: int = 42
    enabled_operations: tuple[str, ...] = ("REMOVE", "REPLACE")
    incremental_nll_enabled: bool = True

    def __post_init__(self):
        self.enabled_operations = tuple(self.enabled_operations)
        if (not self.enabled_operations
                or len(set(self.enabled_operations)) != len(self.enabled_operations)
                or any(operation not in OPERATIONS for operation in self.enabled_operations)):
            raise ValueError("enabled_operations must be a nonempty unique subset of ADD, REMOVE, REPLACE")
        for name in ("num_agents", "top_k_plans", "mcts_simulations", "max_edit_depth", "patience"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.window_size < 2 or self.max_evaluations < 3:
            raise ValueError("window_size >= 2 and max_evaluations >= 3 required")
        # None is an unset sentinel, used while building CLI defaults. Search
        # itself requires an explicit coefficient, including explicit 0.0.
        if self.lambda_sparse is not None and (
                not math.isfinite(self.lambda_sparse) or self.lambda_sparse < 0):
            raise ValueError("lambda_sparse must be finite and nonnegative")
        if (not all(math.isfinite(value) for value in
                    (self.exploration, self.widening))
                or min(self.exploration, self.replacement_candidates) < 0
                or self.widening <= 0 or self.seed < 0):
            raise ValueError("invalid search parameters")


def assign_edge_ownership(windows, num_nodes):
    """First containing window owns a pair permanently, across all rounds.

    Window i is served by persistent agent i % num_agents in refine_graph.
    Overlapping windows never share an editable pair, even in different rounds.
    """
    owners = {}
    owned_by_window = []
    for index, window in enumerate(windows):
        owned = []
        for edge in combinations(sorted(window), 2):
            if edge not in owners:
                owners[edge] = index
                owned.append(edge)
        owned_by_window.append(frozenset(owned))
    if len(owners) != num_nodes * (num_nodes - 1) // 2:
        raise ValueError("routing did not cover every legal unordered node pair")
    return owned_by_window


def window_actions(cpu_adjacency, owned_edges, touched, rng, replacements,
                   enabled_operations=("REMOVE", "REPLACE")):
    """Independent shuffled operation pools; candidate generation is unchanged."""
    existing, missing = [], []
    for edge in sorted(owned_edges - touched):
        (existing if cpu_adjacency[edge[0], edge[1]] else missing).append(edge)
    actions = {
        "ADD": [Edit("ADD", new=edge) for edge in missing] if "ADD" in enabled_operations else [],
        "REMOVE": [Edit("REMOVE", old=edge) for edge in existing] if "REMOVE" in enabled_operations else [],
        "REPLACE": [],
    }
    for new in missing:
        if "REPLACE" in enabled_operations and existing and replacements:
            indices = rng.choice(len(existing), min(replacements, len(existing)), replace=False)
            actions["REPLACE"].extend(Edit("REPLACE", old=existing[int(index)], new=new) for index in indices)
    for pool in actions.values():
        rng.shuffle(pool)
    return actions


@dataclass
class UCTNode:
    edit_sequence: tuple[Edit, ...]
    dynamics_loss: float
    complexity: float  # Global mean degree.
    depth: int
    touched: frozenset[Edge]
    closed: bool = False
    untried: dict[str, list[Edit | None]] | None = None
    children: dict[Edit | None, UCTNode] = field(default_factory=dict)
    visits: int = 0
    value_sum: float = 0.0


@dataclass(frozen=True)
class LocalEditPlan:
    agent_id: int
    window_index: int
    window: tuple[int, ...]
    edit_sequence: tuple[Edit, ...]
    final_local_adjacency: np.ndarray
    search_dynamics_loss: float
    search_objective: float
    depth: int
    attempts: dict[str, int]

    def record(self):
        return {
            "agent_id": self.agent_id, "window_index": self.window_index,
            "window": list(self.window), "edit_sequence": [asdict(edit) for edit in self.edit_sequence],
            "final_local_adjacency": self.final_local_adjacency.tolist(),
            "search_dynamics_loss": self.search_dynamics_loss,
            "search_objective": self.search_objective, "depth": self.depth,
            "attempts": self.attempts,
        }


@torch.no_grad()
def local_search(snapshot, window, owned_edges, agent_id, window_index, scorer, config, rng):
    """One fresh multi-step UCT tree; return deduplicated complete rollout plans."""
    started_evaluations, started_hits = scorer.evaluations, scorer.hits
    started_requests = scorer.requests
    started_incremental = getattr(scorer, "incremental_nll_evaluation_count", 0)
    started_full = getattr(scorer, "full_nll_evaluation_count", 0)
    attempts = Counter()
    pool_sizes, expanded, evaluated = Counter(), Counter(), Counter()
    root_pool_sizes = Counter()
    evaluated_pairs = set()
    candidates = {}
    root = UCTNode((), snapshot.loss, snapshot.mean_degree, 0, frozenset())
    base = objective(root.dynamics_loss, root.complexity, config.lambda_sparse)
    low, high = math.inf, -math.inf
    completed = 0

    def terminal(node):
        return node.closed or node.depth >= config.max_edit_depth or len(node.touched) == len(owned_edges)

    def actions(node):
        if node.untried is None:
            node.untried = window_actions(snapshot.cpu_adjacency, owned_edges, node.touched, rng,
                                          config.replacement_candidates, config.enabled_operations)
            for operation in OPERATIONS:
                pool_sizes[operation] += len(node.untried[operation])
                if node is root:
                    root_pool_sizes[operation] = len(node.untried[operation])
            if node.depth:
                # None ends the search plan; it is not a graph edit and is never
                # emitted in edit_sequence. This makes max_edit_depth an upper
                # bound rather than forcing every accepted plan to have depth 3.
                node.untried["STOP"] = [None]
        return node.untried

    def pop_untried(node):
        pools = node.untried
        available = [operation for operation in config.enabled_operations if pools[operation]]
        remaining_edits = sum(len(pools[operation]) for operation in available)
        # Preserve the stop action's uniform position among remaining actions;
        # it is not a fourth edit type competing for balanced expansion.
        if pools.get("STOP") and int(rng.integers(remaining_edits + 1)) == 0:
            return pools["STOP"].pop()
        counts = Counter(edit.operation for edit in node.children if edit is not None)
        minimum = min(counts[operation] for operation in available)
        tied = [operation for operation in available if counts[operation] == minimum]
        operation = tied[int(rng.integers(len(tied)))]
        return pools[operation].pop()

    def advance(node, edit):
        if edit is None:
            return UCTNode(node.edit_sequence, node.dynamics_loss,
                           node.complexity, node.depth, node.touched, closed=True)
        attempts[edit.operation] += 1
        sequence = node.edit_sequence + (edit,)
        evaluations_before = scorer.evaluations
        loss = scorer.score_edits(snapshot, sequence)
        # Attribute an uncached candidate evaluation to its newly appended edit,
        # not every prefix operation. Cache hits and failed quota calls add zero.
        evaluated[edit.operation] += scorer.evaluations - evaluations_before
        # Record only AFTER successful scoring, including cache hits. A scored
        # prefix is itself a complete candidate graph even if a later rollout
        # transition exhausts the quota; that does not complete the simulation.
        evaluated_pairs.update(edge for item in sequence for edge in (item.old, item.new)
                               if edge is not None)
        touched = node.touched | frozenset(edge for edge in (edit.old, edit.new) if edge is not None)
        net_edges = sum(int(item.new is not None) - int(item.old is not None) for item in sequence)
        complexity = (snapshot.degree_sum + 2 * net_edges) / len(snapshot.cpu_adjacency)
        return UCTNode(sequence, loss, complexity, node.depth + 1, touched)

    def uct_score(child, parent_visits):
        mean_reward = child.value_sum / max(child.visits, 1)
        normalized_reward = 0.0
        if all(math.isfinite(value) for value in (mean_reward, low, high)):
            normalized_reward = (mean_reward - low) / max(high - low, 1e-8)
            normalized_reward = min(1.0, max(0.0, normalized_reward))
        value = normalized_reward + config.exploration * math.sqrt(
            math.log(parent_visits + 1) / max(child.visits, 1)
        )
        if not math.isfinite(value):
            raise ValueError("UCT score must be finite")
        return value

    # With ADD disabled, an edgeless owned region has no legal edit. It must
    # return no plans rather than selecting max() from an empty child set.
    if not terminal(root) and not any(actions(root).values()):
        root.closed = True

    for _ in range(config.mcts_simulations):
        if terminal(root):
            if root.closed:
                # A complete no-edit simulation at the already scored snapshot.
                # This region has no enabled action, but has been searched.
                completed += 1
            break
        node, path = root, [root]
        try:
            # Current graph = immutable snapshot + this node's edit_sequence.
            # Untouched edges still match the snapshot for action generation.
            while not terminal(node):
                untried = actions(node)
                width = max(1, math.ceil(config.widening * math.sqrt(node.visits + 1)))
                if any(untried.values()) and len(node.children) < width:
                    edit = pop_untried(node)
                    child = advance(node, edit)
                    node.children[edit] = child
                    if edit is not None:
                        expanded[edit.operation] += 1
                    node = child
                    path.append(node)
                    break
                node = max(node.children.values(), key=lambda child: uct_score(child, node.visits))
                path.append(node)
            # Complete the whole plan before ranking it. Rollout intermediates
            # are not advertised as complete plans if the quota expires.
            final = node
            while not terminal(final):
                pools = window_actions(snapshot.cpu_adjacency, owned_edges, final.touched, rng,
                                       config.replacement_candidates, config.enabled_operations)
                # Rollout policy stays uniform over individual legal actions;
                # only admission into the persistent tree is type-balanced.
                legal = [edit for pool in pools.values() for edit in pool]
                if final.depth:
                    legal.append(None)
                rng.shuffle(legal)
                final = advance(final, legal.pop())
        except BudgetExhausted:
            break
        completed += 1
        final_objective = objective(final.dynamics_loss, final.complexity, config.lambda_sparse)
        reward = base - final_objective
        if not math.isfinite(reward):
            raise ValueError("MCTS reward must be finite")
        low, high = min(low, reward), max(high, reward)
        for visited in path:
            visited.visits += 1
            visited.value_sum += reward
        key = edge_changes(snapshot.cpu_adjacency, final.edit_sequence)
        if key not in candidates:
            candidates[key] = final
    ranked = sorted(candidates.items(), key=lambda item:
                    (objective(item[1].dynamics_loss, item[1].complexity, config.lambda_sparse),
                     item[1].depth, item[0]))
    plans = []
    for _, final in ranked[:config.top_k_plans]:
        plan_attempts = Counter(edit.operation for edit in final.edit_sequence)
        plans.append(LocalEditPlan(
            agent_id, window_index, tuple(window), final.edit_sequence,
            local_adjacency(snapshot.cpu_adjacency, window, final.edit_sequence),
            final.dynamics_loss, objective(final.dynamics_loss, final.complexity, config.lambda_sparse),
            final.depth, {operation: plan_attempts[operation] for operation in OPERATIONS},
        ))
    return plans, {
        "agent_id": agent_id, "window_index": window_index, "window": list(window),
        "owned_edges": [list(edge) for edge in sorted(owned_edges)],
        "completed_simulations": completed, "complete_candidate_count": len(candidates),
        "evaluated_pairs": [list(edge) for edge in sorted(evaluated_pairs)],
        "evaluated_candidate_pairs": len(evaluated_pairs),
        "returned_plan_count": len(plans),
        "operation_pool_size": {operation: pool_sizes[operation] for operation in OPERATIONS},
        "operation_root_pool_size": {operation: root_pool_sizes[operation] for operation in OPERATIONS},
        "operation_expanded": {operation: expanded[operation] for operation in OPERATIONS},
        "operation_evaluated": {operation: evaluated[operation] for operation in OPERATIONS},
        "operation_attempts": {operation: attempts[operation] for operation in OPERATIONS},
        "evaluations": scorer.evaluations - started_evaluations,
        "incremental_nll_enabled": config.incremental_nll_enabled,
        "incremental_nll_evaluation_count": getattr(scorer, "incremental_nll_evaluation_count", 0) - started_incremental,
        "full_nll_evaluation_count": getattr(scorer, "full_nll_evaluation_count", 0) - started_full,
        "cache_hits": scorer.hits - started_hits, "cache_requests": scorer.requests - started_requests,
        "plans": [plan.record() for plan in plans],
    }


def coordinate_global(current, current_loss, plans, owned_by_window, selector,
                      config, round_number, remaining, cpu_adjacency, evaluator="gnn"):
    """Greedily accept whole plans, with fresh full-global evaluation each step."""
    pending = list(enumerate(plans))
    if any(edit.operation not in config.enabled_operations
           for _, plan in pending for edit in plan.edit_sequence):
        raise ValueError("global plan contains a disabled operation")
    loss_key = "nll" if evaluator == "query_fitted_transition" else "selection_dynamics_loss"
    accepted, history = [], []
    degree_sum = int(cpu_adjacency.sum(dtype=np.int64))
    current_objective = objective(current_loss, degree_sum / len(current), config.lambda_sparse)
    budget_stopped = False
    if not pending:
        history.append({"round": round_number, "step": 0,
                        "objective_before": current_objective, "candidates": [],
                        "accepted_plan_id": None, "stop_reason": "no_complete_plans"})
    while pending:
        # Leave one evaluation for the mandatory post-acceptance full forward.
        # Do not choose a winner from an incompletely evaluated candidate set.
        if remaining() < len(pending) + 1:
            budget_stopped = True
            history.append({"round": round_number, "step": len(history) + 1,
                            "objective_before": current_objective, "candidates": [],
                            "accepted_plan_id": None, "stop_reason": "budget_exhausted"})
            break
        trials = []
        best = None
        for plan_id, plan in pending:
            changes = edge_changes(cpu_adjacency, plan.edit_sequence, plan.window,
                                   owned_by_window[plan.window_index])
            candidate = apply_plan(current, plan.edit_sequence, plan.window,
                                   owned_by_window[plan.window_index], cpu_adjacency)
            loss = selector.full_score(candidate)
            candidate_degree_sum = degree_sum + 2 * sum(sign for _, _, sign in changes)
            score = objective(loss, candidate_degree_sum / len(current), config.lambda_sparse)
            trials.append({"plan_id": plan_id, "agent_id": plan.agent_id,
                           loss_key: loss, "global_objective": score,
                           "improvement": current_objective - score})
            if score < current_objective - 1e-12 and (best is None or score < best[0]):
                best = (score, plan_id, plan, candidate, changes, candidate_degree_sum)
        step = {"round": round_number, "step": len(history) + 1,
                "objective_before": current_objective, "candidates": trials,
                "accepted_plan_id": None}
        history.append(step)
        if best is None:
            step["stop_reason"] = "no_improving_complete_plan"
            break
        _, plan_id, plan, candidate, changes, degree_sum = best
        previous_loss, previous_objective = current_loss, current_objective
        # Commit the entire sequence once, then recompute the full global loss.
        # No intermediate edit is published and no old local gain is reused.
        current = candidate
        current_loss = selector.full_score(current)
        current_objective = objective(current_loss, degree_sum / len(current), config.lambda_sparse)
        # Rebase later plans against CPU edge states matching the accepted graph.
        # This is a CPU copy once per accepted plan, never a GPU scalar read.
        updated_cpu = cpu_adjacency.copy()
        for u, v, sign in changes:
            updated_cpu[u, v] = updated_cpu[v, u] = int(sign > 0)
        updated_cpu.setflags(write=False)
        cpu_adjacency = updated_cpu
        event = {
            "round": round_number, "agent_id": plan.agent_id, "plan_id": plan_id,
            "window_index": plan.window_index, "window": list(plan.window),
            "edit_sequence": [asdict(edit) for edit in plan.edit_sequence],
            ("nll_before" if evaluator == "query_fitted_transition" else "selection_loss_before"): previous_loss,
            ("nll_after" if evaluator == "query_fitted_transition" else "selection_loss_after"): current_loss,
            "objective_before": previous_objective, "objective_after": current_objective,
        }
        accepted.append(event)
        step.update({"accepted_plan_id": plan_id, "accepted_agent_id": plan.agent_id,
                     "objective_after": current_objective, loss_key: current_loss})
        # At most one complete plan per agent per round. Other agents' gains
        # are recomputed from the NEW current graph at the top of this loop.
        pending = [(index, other) for index, other in pending if other.agent_id != plan.agent_id]
    return current, current_loss, accepted, history, budget_stopped


def allocate_round_budget(window_indices, owned_by_window, config, available_budget):
    """Reserve complete greedy coordination BEFORE assigning worker quotas.

    n groups of up to K plans need at most K*n*(n+1)/2 candidate forwards,
    plus n post-acceptance forwards. The current selection loss is already
    known. Context preparation and final reporting are reserved by the caller.

    Each nonempty worker gets enough uncached scores to finish its first
    rollout: at most min(max_edit_depth, owned_pairs) graph edits. STOP or a
    REPLACE can shorten that rollout, but neither is assumed for this bound.
    """
    for n in range(len(window_indices), 0, -1):
        batch = window_indices[:n]
        minimum_quotas = [min(config.max_edit_depth, len(owned_by_window[index]))
                          for index in batch]
        # Reduce K to one before reducing the number of workers. Once worker
        # reduction is necessary, keep K=1 to preserve the requested priority.
        top_k_options = range(config.top_k_plans, 0, -1) if n == len(window_indices) else (1,)
        for top_k in top_k_options:
            selection_reserve = top_k * n * (n + 1) // 2 + n
            local_budget = available_budget - selection_reserve
            if local_budget < sum(minimum_quotas):
                continue
            extra = local_budget - sum(minimum_quotas)
            quotas = [minimum + extra // n + int(position < extra % n)
                      for position, minimum in enumerate(minimum_quotas)]
            return {
                "window_indices": batch, "effective_num_agents": n,
                "effective_top_k": top_k,
                "local_search_budget_reserved": local_budget,
                "global_selection_budget_reserved": selection_reserve,
                "local_quotas": quotas,
            }
    return None


def refine_graph(model, initial, routing_scores, search_query, selection_query,
                 config: SearchConfig, progress=None, *, scorer_factory=None, evaluator="gnn"):
    """Parallel search with distinct coverage, round reservations and dynamic patience."""
    started = time.perf_counter()
    if config.lambda_sparse is None:
        raise ValueError("lambda_sparse must be explicitly configured; use 0.0 for the ablation")
    validate_adjacency(initial)
    current = initial.detach().to(dtype=torch.float32).clone()
    windows, _, routing_statistics = build_full_coverage_windows(routing_scores, config.window_size)
    window_count = len(windows)
    total_possible_pairs = len(current) * (len(current) - 1) // 2
    owned_by_window = assign_edge_ownership(windows, len(current))
    # Diagnostic only; updated with the actual worker count of each started round.
    rounds_per_full_pass = math.ceil(window_count / config.num_agents)
    loss_name = "nll" if evaluator == "query_fitted_transition" else "bce"
    if scorer_factory is None:
        model.eval().requires_grad_(False)
        search = IncrementalDynamicsScorer(model, search_query)
        selector = IncrementalDynamicsScorer(model, selection_query)
        agent_scorers = [
            IncrementalDynamicsScorer(model, search_query, encoded=search.encoded)
            for _ in range(config.num_agents)
        ]
    else:
        search = scorer_factory(search_query)
        selector = scorer_factory(selection_query)
        agent_scorers = [scorer_factory(search_query) for _ in range(config.num_agents)]
    prepared = search.prepare(current)
    initial_search_loss = prepared.loss
    initial_degree_sum = prepared.degree_sum
    current_degree_sum = initial_degree_sum
    current_loss = selector.full_score(current)
    initial_selection_evaluations = selector.evaluations
    initial_selection_loss = current_loss
    initial_objective = objective(current_loss, prepared.mean_degree, config.lambda_sparse)
    search_history, agent_history, global_history, edit_history = [], [], [], []
    returned_counts, accepted_counts, attempts = Counter(), Counter(), Counter()
    pool_sizes, expanded_operations, evaluated_operations = Counter(), Counter(), Counter()
    # Empty windows need no search and are complete from the start.
    visited_windows = {i for i, owned in enumerate(owned_by_window) if not owned}
    window_completions = [0] * window_count
    evaluated_pairs = set()
    cursor = stale = round_number = 0
    first_full_window_coverage_round = 0 if len(visited_windows) == window_count else None
    context_dirty = False
    stop_reason = None
    budget_exhausted = False
    budget_failure = None
    reserved_totals = Counter()
    effective_num_agents = 0
    effective_top_k = None  # No effective K exists until a feasible round starts.

    def evaluation_count():
        # Read worker counters only while idle or after every future has joined.
        return search.evaluations + selector.evaluations + sum(s.evaluations for s in agent_scorers)

    def remaining():
        # This final reporting evaluation can never be spent by either search phase.
        return config.max_evaluations - 1 - evaluation_count()

    def coverage_statistics():
        candidate_coverage = len(evaluated_pairs) / total_possible_pairs
        window_coverage = len(visited_windows) / window_count
        complete = len(visited_windows) == window_count
        completed_passes = min(
            (window_completions[i] for i, owned in enumerate(owned_by_window) if owned),
            default=0,
        )
        return {
            "total_windows": window_count, "completed_windows": len(visited_windows),
            "window_coverage": window_coverage,
            "total_possible_pairs": total_possible_pairs,
            "evaluated_candidate_pairs": len(evaluated_pairs),
            "candidate_pair_coverage": candidate_coverage,
            "completed_window_passes": completed_passes,
            "full_window_coverage_completed": complete,
            # Preserve old names, with pair metrics now denoting actual scored pairs.
            "pair_coverage": candidate_coverage, "actual_pair_coverage": candidate_coverage,
            "actual_window_coverage": window_coverage,
            "whether_full_coverage_completed": complete, "full_coverage_completed": complete,
        }

    with ThreadPoolExecutor(max_workers=config.num_agents, thread_name_prefix="local-mcts") as executor:
        while True:
            # Patience is a normal stop, checked before planning or preparing
            # another round, even if the remaining evaluation budget is low.
            if first_full_window_coverage_round is not None and stale >= config.patience:
                stop_reason = "no_improvement"
                break
            candidate_indices = list(range(cursor, min(cursor + config.num_agents, window_count)))
            context_reserve = int(context_dirty)
            available_budget = remaining() - context_reserve
            allocation = allocate_round_budget(
                candidate_indices, owned_by_window, config, available_budget,
            )
            if allocation is None:
                # Do not prepare a new context or launch any worker unless a
                # complete local rollout AND complete coordination can be funded.
                budget_exhausted = True
                stop_reason = "budget_exhausted"
                budget_failure = {
                    "attempted_round": round_number + 1,
                    "available_budget": remaining(),
                    "search_context_budget_required": context_reserve,
                    "minimum_local_search_budget": min(
                        config.max_edit_depth, len(owned_by_window[candidate_indices[0]])),
                    "minimum_global_selection_budget": 2,  # n=K=1
                }
                break
            round_number += 1
            batch = allocation["window_indices"]
            quotas = allocation["local_quotas"]
            effective_num_agents = allocation["effective_num_agents"]
            effective_top_k = allocation["effective_top_k"]
            rounds_per_full_pass = math.ceil(window_count / effective_num_agents)
            round_config = replace(config, top_k_plans=effective_top_k)
            local_reserve = allocation["local_search_budget_reserved"]
            selection_reserve = allocation["global_selection_budget_reserved"]
            reserved_totals["local"] += local_reserve
            reserved_totals["global"] += selection_reserve
            local_before = sum(s.evaluations for s in agent_scorers)
            selection_before = selector.evaluations

            if context_dirty:
                prepared = search.prepare(current)
                context_dirty = False
            snapshot = replace(prepared, adjacency=current, cache_identity=object())
            futures = []
            for position, window_index in enumerate(batch):
                agent_id = window_index % config.num_agents
                scorer = agent_scorers[agent_id]
                scorer.cache.clear()
                # Sum(quotas) = available_budget - selection_reserve. No worker
                # can borrow another worker's quota or any global reservation.
                scorer.max_evaluations = scorer.evaluations + quotas[position]
                rng = np.random.default_rng(np.random.SeedSequence(
                    [config.seed, round_number, agent_id, window_index]))
                future = executor.submit(
                    local_search, snapshot, windows[window_index], owned_by_window[window_index],
                    agent_id, window_index, scorer, round_config, rng,
                )
                futures.append((window_index, agent_id, quotas[position], future))
            # Submit all workers first; join all before merging any mutable statistics.
            results = [future.result() for _, _, _, future in futures]
            plans, records = [], []
            for (window_index, agent_id, quota, _), (proposed, record) in zip(futures, results):
                record["evaluation_quota"] = quota
                record["effective_top_k"] = effective_top_k
                record["accepted_plan_count"] = 0
                for plan in proposed:
                    if (plan.agent_id != agent_id or plan.window_index != window_index
                            or not 1 <= plan.depth <= config.max_edit_depth
                            or plan.depth != len(plan.edit_sequence)):
                        raise ValueError("agent returned a mismatched plan")
                    edge_changes(snapshot.cpu_adjacency, plan.edit_sequence,
                                 windows[window_index], owned_by_window[window_index])
                    expected = local_adjacency(snapshot.cpu_adjacency, windows[window_index],
                                               plan.edit_sequence)
                    if not np.array_equal(expected, plan.final_local_adjacency):
                        raise ValueError("plan edits and final local adjacency disagree")
                    plans.append(plan)
                returned_counts[agent_id] += len(proposed)
                attempts.update(record["operation_attempts"])
                pool_sizes.update(record["operation_pool_size"])
                expanded_operations.update(record["operation_expanded"])
                evaluated_operations.update(record["operation_evaluated"])
                evaluated_pairs.update(tuple(edge) for edge in record["evaluated_pairs"])
                records.append(record)
                if record["completed_simulations"] > 0 or not owned_by_window[window_index]:
                    visited_windows.add(window_index)
                    window_completions[window_index] += 1

            before = objective(current_loss, current_degree_sum / len(current), config.lambda_sparse)
            # The coordinator gets its own absolute limit. It still compares the
            # complete pending set before choosing each winner, with no cache assumption.
            selection_limit = selection_before + selection_reserve
            selector.max_evaluations = selection_limit
            current, current_loss, accepted, selections, budget_stopped = coordinate_global(
                current, current_loss, plans, owned_by_window, selector, round_config, round_number,
                lambda: selection_limit - selector.evaluations, snapshot.cpu_adjacency,
                evaluator=evaluator,
            )
            selector.max_evaluations = None
            # Reservations are not charges: fewer returned plans, cache hits,
            # or early rejection leave their unused allowance available next round.
            local_used = sum(s.evaluations for s in agent_scorers) - local_before
            selection_used = selector.evaluations - selection_before
            unused_reserved = local_reserve + selection_reserve - local_used - selection_used
            context_dirty = bool(accepted)
            current_degree_sum += 2 * sum(
                int(edit["new"] is not None) - int(edit["old"] is not None)
                for event in accepted for edit in event["edit_sequence"]
            )
            edit_history.extend(accepted)
            global_history.extend(selections)
            for event in accepted:
                accepted_counts[event["agent_id"]] += 1
            for record in records:
                record["accepted_plan_count"] = sum(event["agent_id"] == record["agent_id"] for event in accepted)
                agent_operations = Counter(
                    edit["operation"] for event in accepted
                    if event["agent_id"] == record["agent_id"]
                    for edit in event["edit_sequence"]
                )
                record["operation_accepted"] = {operation: agent_operations[operation] for operation in OPERATIONS}
            agent_history.append({"round": round_number,
                                  ("snapshot_nll" if evaluator == "query_fitted_transition" else "snapshot_search_loss"): snapshot.loss,
                                  "agents": records})
            after = objective(current_loss, current_degree_sum / len(current), config.lambda_sparse)

            # Only advance over windows actually assigned to this round. A reduced
            # batch leaves every unassigned window at the front of the next batch.
            cursor += len(batch)
            if cursor == window_count:
                cursor = 0
            coverage = coverage_statistics()
            if first_full_window_coverage_round is None:
                stale = 0
                if coverage["full_window_coverage_completed"]:
                    first_full_window_coverage_round = round_number
            else:
                stale = 0 if accepted else stale + 1
            row = {
                "round": round_number,
                **({"nll": current_loss, "edge_count": current_degree_sum // 2} if evaluator == "query_fitted_transition" else {
                    "selection_dynamics_loss": current_loss, f"selection_{loss_name}": current_loss,
                }),
                "evaluator": evaluator, "evaluator_loss_name": loss_name,
                "global_objective_before": before, "global_objective": after,
                "objective_improvement": before - after, "accepted_plan_count": len(accepted),
                # Observation-only deltas let the evaluator reconstruct a CPU
                # reporting graph without exposing truth to the search/scorers.
                "accepted_edit_sequences": [event["edit_sequence"] for event in accepted],
                **coverage,
                "rounds_per_full_pass": rounds_per_full_pass,
                "first_full_window_coverage_round": first_full_window_coverage_round,
                "patience": config.patience, "final_stale": stale,
                "no_improvement_rounds": stale, "evaluations": evaluation_count(),
                "total_evaluation_budget": config.max_evaluations,
                "available_budget": available_budget,
                "search_context_budget_reserved": context_reserve,
                "local_search_budget_reserved": local_reserve,
                "global_selection_budget_reserved": selection_reserve,
                "local_search_budget_used": local_used,
                "global_selection_budget_used": selection_used,
                "unused_reserved_budget": unused_reserved,
                "effective_num_agents": effective_num_agents, "effective_top_k": effective_top_k,
                "budget_exhausted": budget_stopped,
            }
            search_history.append(row)
            if progress:
                progress(row)
            if budget_stopped:
                budget_exhausted = True
                stop_reason = "budget_exhausted"
                break

    # All workers have joined. This reserved evaluation cannot affect decisions.
    refined_search_loss = search.full_score(current)
    accepted_operations = Counter(
        edit["operation"] for event in edit_history for edit in event["edit_sequence"]
    )
    requests = sum(s.requests for s in agent_scorers)
    hits = sum(s.hits for s in agent_scorers)
    local_used_total = sum(s.evaluations for s in agent_scorers)
    selection_used_total = selector.evaluations - initial_selection_evaluations
    final_mean_degree = current_degree_sum / len(current)
    final_objective = objective(current_loss, final_mean_degree, config.lambda_sparse)
    summary = {
        "configuration": asdict(config), "window_count": window_count,
        "enabled_operations": list(config.enabled_operations),
        "incremental_nll_enabled": config.incremental_nll_enabled,
        "incremental_nll_evaluation_count": sum(
            getattr(scorer, "incremental_nll_evaluation_count", 0)
            for scorer in (search, selector, *agent_scorers)
        ),
        "full_nll_evaluation_count": sum(
            getattr(scorer, "full_nll_evaluation_count", 0)
            for scorer in (search, selector, *agent_scorers)
        ),
        "evaluator": evaluator, "evaluator_loss_name": loss_name,
        **coverage_statistics(),
        "rounds_per_full_pass": rounds_per_full_pass,
        "patience": config.patience, "final_stale": stale,
        "first_full_window_coverage_round": first_full_window_coverage_round,
        **({"initial_nll": initial_search_loss,
            "refined_nll": refined_search_loss} if evaluator == "query_fitted_transition" else {
            f"initial_dynamics_{loss_name}": initial_search_loss,
            f"refined_dynamics_{loss_name}": refined_search_loss,
            f"initial_selection_{loss_name}": initial_selection_loss,
            f"refined_selection_{loss_name}": current_loss,
        }),
        "initial_edge_density": initial_degree_sum / (len(initial) * (len(initial) - 1)),
        "refined_edge_density": current_degree_sum / (len(current) * (len(current) - 1)),
        "initial_mean_degree": initial_degree_sum / len(initial),
        "refined_mean_degree": final_mean_degree,
        "initial_global_objective": initial_objective,
        "refined_global_objective": final_objective,
        "global_objective_improvement": initial_objective - final_objective,
        "operation_pool_size": {op: pool_sizes[op] for op in OPERATIONS},
        "operation_expanded": {op: expanded_operations[op] for op in OPERATIONS},
        "operation_evaluated": {op: evaluated_operations[op] for op in OPERATIONS},
        "operation_attempts": {op: attempts[op] for op in OPERATIONS},
        "operation_accepted": {op: accepted_operations[op] for op in OPERATIONS},
        "agent_returned_plans": {str(i): returned_counts[i] for i in range(config.num_agents)},
        "agent_accepted_plans": {str(i): accepted_counts[i] for i in range(config.num_agents)},
        "candidate_count": sum(record["complete_candidate_count"] for row in agent_history for record in row["agents"]),
        "cache_requests": requests, "cache_hits": hits, "cache_hit_rate": hits / max(requests, 1),
        "total_evaluations": evaluation_count(),
        "local_candidate_evaluations": local_used_total, "local_search_evaluations": local_used_total,
        "global_selection_evaluations": selector.evaluations,
        "search_context_evaluations": search.evaluations, "selection_evaluations": selector.evaluations,
        "total_evaluation_budget": config.max_evaluations,
        "local_search_budget_reserved": reserved_totals["local"],
        "global_selection_budget_reserved": reserved_totals["global"],
        "local_search_budget_used": local_used_total,
        "global_selection_budget_used": selection_used_total,
        "initial_global_selection_evaluations": initial_selection_evaluations,
        "unused_reserved_budget": reserved_totals["local"] + reserved_totals["global"] - local_used_total - selection_used_total,
        "unspent_evaluation_budget": config.max_evaluations - evaluation_count(),
        "effective_num_agents": effective_num_agents, "effective_top_k": effective_top_k,
        "budget_exhausted": budget_exhausted, "budget_failure": budget_failure,
        "budget_accounting": "Summary reserved/unused fields sum per-round reservation events. Unused allowance is released, so cumulative reservations may exceed the physical budget. Actual usage plus context and initial selection evaluations equals total_evaluations.",
        "evaluation_budget_semantics": (
            "All Stage-2 graph loss computations: context preparation, uncached local candidates, "
            "global selection, post-acceptance full evaluation, final reporting. "
            + ("Every evaluator uses full Query." if evaluator == "query_fitted_transition"
               else "Independent reporting is separate.")
        ),
        "pair_coverage_semantics": "A unique unordered pair appearing in any successfully scored complete candidate graph, including scored prefixes and cache hits; not independent testing or exhaustive exploration of that pair.",
        "operation_count_semantics": "Attempts count local proposed transitions including cache hits and quota-exhausting attempts; accepted counts whole-plan operations committed globally. Plan attempts describe its complete sequence.",
        "operation_expansion_semantics": (
            "Pool size sums initial candidate counts over lazily initialized tree nodes, including deeper nodes; "
            "agent operation_root_pool_size records only its initial root pools. Rollout-only pools are excluded. "
            "Expanded counts successful edit children attached to the tree, excluding rollout-only steps and STOP. "
            "Evaluated counts uncached local candidate computations in expansion and rollout, attributed to the last "
            "appended operation; cache hits, quota failures and global selection calls are excluded. "
            "Same edits in distinct tree states are distinct candidates."
        ),
        "routing": routing_statistics,
        "ownership": "Pair -> first containing window i -> persistent agent i % num_agents",
        "completed_rounds": round_number, "stop_reason": stop_reason,
        "search_seconds": time.perf_counter() - started,
    }
    return {
        "initial_adjacency": initial.detach().cpu(), "refined_adjacency": current.detach().cpu(),
        "search_history": search_history, "agent_history": agent_history,
        "global_selection_history": global_history, "edit_history": edit_history, "summary": summary,
    }
