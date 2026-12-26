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
    has its own scorer, cache and counters. Optional limits are for other callers.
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
    num_agents: int = 24  # Concurrent workers, not windows per round.
    top_k_plans: int = 5
    mcts_simulations: int = 64
    max_edit_depth: int = 3
    patience: int = 5
    remove_batch_size: int = 20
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
        for name in ("num_agents", "top_k_plans", "mcts_simulations", "max_edit_depth", "patience", "remove_batch_size"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.window_size < 2:
            raise ValueError("window_size >= 2 required")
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

    Workers may serve many windows; ownership belongs to the window itself.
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
    agent_id: int  # Legacy field name: scorer-owning worker, NOT acceptance identity.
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
            "agent_id": self.agent_id, "worker_id": self.agent_id, "window_index": self.window_index,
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
        # not every prefix operation. Cache hits add zero.
        evaluated[edit.operation] += scorer.evaluations - evaluations_before
        # Record only AFTER successful scoring, including cache hits. A scored
        # prefix is itself a complete candidate graph. Coverage is diagnostic;
        # no evaluation limit truncates a Stage-2 simulation.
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
        # Complete the whole plan before ranking it; intermediates are not
        # advertised as finished rollout plans.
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
        "agent_id": agent_id, "worker_id": agent_id, "window_index": window_index, "window": list(window),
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
                      config, round_number, cpu_adjacency, evaluator="gnn"):
    """Greedily accept whole plans, with fresh full-global evaluation each step."""
    pending = list(enumerate(plans))
    if any(edit.operation not in config.enabled_operations
           for _, plan in pending for edit in plan.edit_sequence):
        raise ValueError("global plan contains a disabled operation")
    loss_key = "nll" if evaluator == "query_fitted_transition" else "selection_dynamics_loss"
    accepted, history = [], []
    degree_sum = int(cpu_adjacency.sum(dtype=np.int64))
    current_objective = objective(current_loss, degree_sum / len(current), config.lambda_sparse)
    if not pending:
        history.append({"round": round_number, "step": 0,
                        "objective_before": current_objective, "candidates": [],
                        "accepted_plan_id": None, "stop_reason": "no_complete_plans"})
    while pending:
        trials = []
        best = None
        for plan_id, plan in pending:
            try:
                changes = edge_changes(cpu_adjacency, plan.edit_sequence, plan.window,
                                       owned_by_window[plan.window_index])
            except ValueError:
                # A preceding REMOVE batch can invalidate a mixed plan. Keep
                # complete plans atomic; never discard individual edits.
                trials.append({"plan_id": plan_id, "window_index": plan.window_index,
                               "valid": False, "reason": "conflict_with_current_graph"})
                continue
            candidate = apply_plan(current, plan.edit_sequence, plan.window,
                                   owned_by_window[plan.window_index], cpu_adjacency)
            loss = selector.full_score(candidate)
            candidate_degree_sum = degree_sum + 2 * sum(sign for _, _, sign in changes)
            score = objective(loss, candidate_degree_sum / len(current), config.lambda_sparse)
            trials.append({"plan_id": plan_id, "agent_id": plan.agent_id,
                           "worker_id": plan.agent_id, "window_index": plan.window_index,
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
            "round": round_number, "kind": "complete_plan",
            "agent_id": plan.agent_id, "worker_id": plan.agent_id, "plan_id": plan_id,
            "window_index": plan.window_index, "window": list(plan.window),
            "edit_sequence": [asdict(edit) for edit in plan.edit_sequence],
            ("nll_before" if evaluator == "query_fitted_transition" else "selection_loss_before"): previous_loss,
            ("nll_after" if evaluator == "query_fitted_transition" else "selection_loss_after"): current_loss,
            "objective_before": previous_objective, "objective_after": current_objective,
        }
        accepted.append(event)
        step.update({"accepted_plan_id": plan_id, "accepted_agent_id": plan.agent_id,
                     "objective_after": current_objective, loss_key: current_loss})
        # At most one complete plan per WINDOW per round. A worker may serve
        # many windows; all other windows are reconsidered on the NEW graph.
        pending = [(index, other) for index, other in pending if other.window_index != plan.window_index]
    return current, current_loss, accepted, history



def coordinate_remove_batches(current, current_loss, plans, selector, config,
                              round_number):
    """Joint REMOVE scoring, immediate commits, recursive retry on the NEW graph.

    Only pure REMOVE plans enter this path. Mixed plans remain indivisible and
    are returned to coordinate_global. Edges are deduplicated in MCTS rank order.
    """
    # A new coordination call prepares a fresh structure identity. Cached scores
    # from previous calls cannot be reused, even if no batch was accepted there.
    selector.cache.clear()
    stats = {
        "remove_batch_size": config.remove_batch_size,
        "remove_batches_attempted": 0, "remove_batches_accepted": 0,
        "remove_batches_rejected": 0, "remove_edges_proposed": 0,
        "remove_edges_accepted": 0, "remove_edges_rejected": 0,
        "remove_batch_split_count": 0, "remove_batch_size_distribution": {},
        "remove_batch_nll_delta": [],
    }
    history, accepted = [], []
    remaining_plans = [plan for plan in plans
                       if not all(edit.operation == "REMOVE" for edit in plan.edit_sequence)]
    sources = {}
    cpu = cpu_snapshot(current)
    ranked = sorted(plans, key=lambda plan: (
        plan.search_objective, plan.depth, plan.window_index,
        edge_changes(cpu, plan.edit_sequence),
    ))
    for plan in ranked:
        if not all(edit.operation == "REMOVE" for edit in plan.edit_sequence):
            continue
        for edit in plan.edit_sequence:
            edge = edit.old
            if edge not in sources and cpu[edge[0], edge[1]]:
                sources[edge] = {"window_index": plan.window_index, "worker_id": plan.agent_id}
    edges = list(sources)
    stats["remove_edges_proposed"] = len(edges)
    if not edges:
        return current, current_loss, remaining_plans, accepted, history, stats
    # Selector observes the complete selection pool (full Query in empirical
    # mode). Parameters/table are frozen; only graph-dependent caches change.
    prepared = selector.prepare(current)

    def process(batch, split_depth=0):
        nonlocal current, current_loss, prepared, cpu
        # Every proposed edge belongs to exactly one initial batch. Recursive
        # children are disjoint, so no already processed unchanged set is retried.
        batch = [edge for edge in batch if cpu[edge[0], edge[1]]]
        if not batch:
            return
        edits = tuple(Edit("REMOVE", old=edge) for edge in batch)
        before_loss = current_loss
        before = objective(before_loss, prepared.mean_degree, config.lambda_sparse)
        candidate_loss = selector.score_edits(prepared, edits)
        candidate_degree = (prepared.degree_sum - 2 * len(batch)) / len(current)
        candidate_objective = objective(candidate_loss, candidate_degree, config.lambda_sparse)
        candidate = None
        # Keep the independent complete evaluator before a real commit.
        if candidate_objective < before - 1e-12:
            candidate = apply_plan(current, edits, None, None, cpu)
            candidate_loss = selector.full_score(candidate)
            candidate_objective = objective(candidate_loss, candidate_degree, config.lambda_sparse)
        improved = candidate_objective < before - 1e-12
        stats["remove_batches_attempted"] += 1
        sizes = stats["remove_batch_size_distribution"]
        sizes[str(len(batch))] = sizes.get(str(len(batch)), 0) + 1
        stats["remove_batch_nll_delta"].append(candidate_loss - before_loss)
        record = {
            "round": round_number, "kind": "remove_batch",
            "batch_id": len(history), "size": len(batch), "edges": [list(edge) for edge in batch],
            "split_depth": split_depth, "split_count": 0, "accepted": improved,
            "nll_before": before_loss, "nll_candidate": candidate_loss,
            "nll_delta": candidate_loss - before_loss,
            "objective_before": before, "candidate_objective": candidate_objective,
        }
        history.append(record)
        if improved:
            # Immediate commit. Subsequent failures never roll this graph back.
            current, current_loss = candidate, candidate_loss
            selector.cache.clear()
            prepared = selector.prepare(current)
            cpu = prepared.cpu_adjacency
            stats["remove_batches_accepted"] += 1
            stats["remove_edges_accepted"] += len(batch)
            accepted.append({
                "round": round_number, "kind": "remove_batch", "batch_id": record["batch_id"],
                "window_indices": sorted({sources[edge]["window_index"] for edge in batch}),
                "edit_sequence": [asdict(edit) for edit in edits],
                "edit_sources": [sources[edge] for edge in batch],
                "nll_before": before_loss, "nll_after": current_loss,
                "objective_before": before, "objective_after": candidate_objective,
            })
        else:
            stats["remove_batches_rejected"] += 1
            if len(batch) > 1:
                stats["remove_batch_split_count"] += 1
                record["split_count"] = 1
                middle = len(batch) // 2
                process(batch[:middle], split_depth + 1)
                # The first half may have committed. Read the NEW prepared
                # counts, losses and graph when evaluating the second half.
                process(batch[middle:], split_depth + 1)
            else:
                stats["remove_edges_rejected"] += 1

    for start in range(0, len(edges), config.remove_batch_size):
        process(edges[start:start + config.remove_batch_size])
    return current, current_loss, remaining_plans, accepted, history, stats


def refine_graph(model, initial, routing_scores, search_query, selection_query,
                 config: SearchConfig, progress=None, *, scorer_factory=None, evaluator="gnn"):
    """One round searches ALL windows, then commits improving batches/plans."""
    started = time.perf_counter()
    if config.lambda_sparse is None:
        raise ValueError("lambda_sparse must be explicitly configured; use 0.0 for the ablation")
    validate_adjacency(initial)
    current = initial.detach().to(dtype=torch.float32).clone()
    windows, _, routing_statistics = build_full_coverage_windows(routing_scores, config.window_size)
    window_count = len(windows)
    if not window_count:
        raise ValueError("routing must return at least one window")
    owned_by_window = assign_edge_ownership(windows, len(current))
    worker_count = min(config.num_agents, window_count)
    loss_name = "nll" if evaluator in ("query_fitted_transition", "nodewise_local") else "bce"
    if scorer_factory is None:
        model.eval().requires_grad_(False)
        search = IncrementalDynamicsScorer(model, search_query)
        selector = IncrementalDynamicsScorer(model, selection_query)
        worker_scorers = [
            IncrementalDynamicsScorer(model, search_query, encoded=search.encoded)
            for _ in range(worker_count)
        ]
    else:
        search = scorer_factory(search_query)
        selector = scorer_factory(selection_query)
        worker_scorers = [scorer_factory(search_query) for _ in range(worker_count)]
    scorers = (search, selector, *worker_scorers)
    # Optional scorer limits exist for other callers, never for this Stage-2.
    for scorer in scorers:
        scorer.max_evaluations = None
    prepared = search.prepare(current)
    initial_search_loss = prepared.loss
    initial_degree_sum = prepared.degree_sum
    current_loss = selector.full_score(current)
    initial_selection_loss = current_loss
    initial_objective = objective(current_loss, prepared.mean_degree, config.lambda_sparse)
    search_history, agent_history, global_history, edit_history = [], [], [], []
    attempts, pool_sizes, expanded_operations, evaluated_operations = (Counter() for _ in range(4))
    returned_counts, accepted_counts = Counter(), Counter()
    evaluated_pairs = set()
    total_possible_pairs = len(current) * (len(current) - 1) // 2
    completed_rounds = stale = 0
    remove_history = []
    remove_totals = Counter()
    remove_sizes = Counter()
    remove_nll_deltas = []

    def evaluation_count():
        # Called only while workers are idle or after every future is joined.
        return sum(scorer.evaluations for scorer in scorers)

    def nll_counts():
        return {
            "incremental_nll_evaluations": sum(
                getattr(scorer, "incremental_nll_evaluation_count", 0) for scorer in scorers),
            "full_nll_evaluations": sum(
                getattr(scorer, "full_nll_evaluation_count", 0) for scorer in scorers),
        }

    def device_statistics():
        if evaluator == "nodewise_local":
            return {
                "evaluator_device": str(search.device),
                "evaluator_backend": "NumPy CPU",
                "query_device": "cpu",
                "query_storage": "NumPy",
                "probability_model": "Node-wise Dynamic P_i(1 | s, k)",
                "smoothing": "Laplace (+1/+2)",
                "frozen_during_search": False,
                "gpu_evaluation_count": sum(scorer.gpu_evaluation_count for scorer in scorers),
                "cpu_evaluation_count": sum(scorer.cpu_evaluation_count for scorer in scorers),
            }
        if evaluator != "query_fitted_transition":
            return {}
        device = search.device
        # Read diagnostics only after workers join; these fields never enter
        # objectives, UCT, candidate ranking, acceptance or patience.
        supports = [scorer.support_statistics() for scorer in scorers]
        lookup_count = sum(row["total_feature_lookups"] for row in supports)
        supported_count = sum(row["supported_feature_lookups"] for row in supports)
        active_supports = [row for row in supports if row["total_feature_lookups"]]
        return {
            "evaluator_device": str(device),
            "evaluator_backend": "NumPy CPU",
            "query_device": "cpu",
            "query_storage": "NumPy",
            "transition_table_device": "cpu",
            "transition_table_storage": "NumPy",
            "scorer_device": str(device),
            "probability_model": "P(x,k)",
            "fit_source": "Full Query",
            "fit_structure": "Initial A0",
            "frozen_during_search": True,
            # Count actual NumPy NLL evaluations, excluding cache hits. The GPU
            # count stays zero even when Stage-1 uses CUDA. Read only after join.
            "gpu_evaluation_count": sum(scorer.gpu_evaluation_count for scorer in scorers),
            "cpu_evaluation_count": sum(scorer.cpu_evaluation_count for scorer in scorers),
            "total_feature_lookups": lookup_count,
            "supported_feature_lookups": supported_count,
            "zero_support_feature_lookups": lookup_count - supported_count,
            "feature_support_coverage": supported_count / lookup_count if lookup_count else 0.0,
            "minimum_feature_support": min(
                (row["minimum_feature_support"] for row in active_supports), default=0),
            "feature_support_sum": sum(row["feature_support_sum"] for row in supports),
            "mean_feature_support": (
                sum(row["feature_support_sum"] for row in supports) / lookup_count
                if lookup_count else 0.0
            ),
        }

    initial_evaluations = evaluation_count()

    def search_shard(worker_id, snapshot, round_number):
        """One submitted task owns one scorer, sequentially serving its shard."""
        scorer = worker_scorers[worker_id]
        results = []
        for window_index in range(worker_id, window_count, worker_count):
            scorer.cache.clear()
            rng = np.random.default_rng(np.random.SeedSequence(
                [config.seed, round_number, worker_id, window_index]))
            proposed, record = local_search(
                snapshot, windows[window_index], owned_by_window[window_index],
                worker_id, window_index, scorer, config, rng,
            )
            results.append((window_index, worker_id, proposed, record))
        return results

    with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="local-mcts") as executor:
        while stale < config.patience:
            round_number = completed_rounds + 1
            round_started = time.perf_counter()
            evaluations_before = evaluation_count()
            round_selection_loss_before = current_loss
            requests_before = sum(scorer.requests for scorer in scorers)
            hits_before = sum(scorer.hits for scorer in scorers)
            if completed_rounds and evaluator != "nodewise_local":
                prepared = search.prepare(current)
            # All shards see exactly this snapshot. No graph changes until join.
            snapshot = replace(prepared, adjacency=current, cache_identity=object())
            before = objective(current_loss, snapshot.mean_degree, config.lambda_sparse)
            futures = [executor.submit(search_shard, worker_id, snapshot, round_number)
                       for worker_id in range(worker_count)]
            results = [result for future in futures for result in future.result()]
            results.sort(key=lambda result: result[0])
            if [result[0] for result in results] != list(range(window_count)):
                raise ValueError("a complete round must search each window exactly once")
            plans, records = [], []
            for window_index, worker_id, proposed, record in results:
                for plan in proposed:
                    if (plan.agent_id != worker_id or plan.window_index != window_index
                            or not 1 <= plan.depth <= config.max_edit_depth
                            or plan.depth != len(plan.edit_sequence)):
                        raise ValueError("worker returned a mismatched plan")
                    edge_changes(snapshot.cpu_adjacency, plan.edit_sequence,
                                 windows[window_index], owned_by_window[window_index])
                    expected = local_adjacency(snapshot.cpu_adjacency, windows[window_index],
                                               plan.edit_sequence)
                    if not np.array_equal(expected, plan.final_local_adjacency):
                        raise ValueError("plan edits and final local adjacency disagree")
                    plans.append(plan)
                returned_counts[worker_id] += len(proposed)
                attempts.update(record["operation_attempts"])
                pool_sizes.update(record["operation_pool_size"])
                expanded_operations.update(record["operation_expanded"])
                evaluated_operations.update(record["operation_evaluated"])
                evaluated_pairs.update(tuple(edge) for edge in record["evaluated_pairs"])
                records.append(record)

            current, current_loss, pending, batch_accepted, batch_records, batch_stats = coordinate_remove_batches(
                current, current_loss, plans, selector, config, round_number,
            )
            # Pure REMOVE plans were processed by the batching path. Mixed and
            # REPLACE plans retain their complete sequences and original greedy
            # best-improvement selection, now keyed by WINDOW rather than worker.
            current, current_loss, plan_accepted, selections = coordinate_global(
                current, current_loss, pending, owned_by_window, selector, config,
                round_number, cpu_snapshot(current), evaluator=evaluator,
            )
            accepted = batch_accepted + plan_accepted
            if evaluator == "nodewise_local":
                if accepted:
                    prepared = search.prepare(current)
                round_search_loss = prepared.loss
            edit_history.extend(accepted)
            global_history.extend(batch_records + selections)
            remove_history.extend(batch_records)
            for key in ("remove_batches_attempted", "remove_batches_accepted", "remove_batches_rejected",
                        "remove_edges_proposed", "remove_edges_accepted", "remove_edges_rejected",
                        "remove_batch_split_count"):
                remove_totals[key] += batch_stats[key]
            remove_sizes.update(batch_stats["remove_batch_size_distribution"])
            remove_nll_deltas.extend(batch_stats["remove_batch_nll_delta"])

            # Keep worker performance statistics separate from per-window
            # acceptance. A single worker may contribute many accepted windows.
            accepted_by_window = {}
            complete_plans_by_window = Counter()
            for event in accepted:
                if event["kind"] == "complete_plan":
                    complete_plans_by_window[event["window_index"]] += 1
                    accepted_counts[event["worker_id"]] += 1
                    sources = [{"window_index": event["window_index"],
                                "worker_id": event["worker_id"]}] * len(event["edit_sequence"])
                else:
                    sources = event["edit_sources"]
                for edit, source in zip(event["edit_sequence"], sources):
                    counts = accepted_by_window.setdefault(source["window_index"], Counter())
                    counts[edit["operation"]] += 1
            for record in records:
                window_index = record["window_index"]
                counts = accepted_by_window.get(window_index, Counter())
                record["accepted_plan_count"] = complete_plans_by_window[window_index]
                record["operation_accepted"] = {operation: counts[operation] for operation in OPERATIONS}
            agent_history.append({
                "round": round_number, "workers": worker_count,
                ("snapshot_nll" if evaluator == "query_fitted_transition" else "snapshot_search_loss"): snapshot.loss,
                "agents": records,
            })
            current_degree_sum = initial_degree_sum + 2 * sum(
                int(edit["new"] is not None) - int(edit["old"] is not None)
                for event in edit_history for edit in event["edit_sequence"])
            after = objective(current_loss, current_degree_sum / len(current), config.lambda_sparse)
            stale = 0 if accepted else stale + 1
            # Increment only after ALL windows and BOTH coordination phases.
            completed_rounds += 1
            operation_accepted = Counter(edit["operation"] for event in accepted for edit in event["edit_sequence"])
            requests = sum(scorer.requests for scorer in scorers)
            hits = sum(scorer.hits for scorer in scorers)
            row = {
                "round": completed_rounds, "completed_rounds": completed_rounds,
                "total_windows": window_count, "completed_windows": len(records),
                "window_coverage": len(records) / window_count,
                "completed_window_passes": completed_rounds,
                "full_window_coverage_completed": True,
                "first_full_window_coverage_round": 1,
                "total_possible_pairs": total_possible_pairs,
                "evaluated_candidate_pairs": len(evaluated_pairs),
                "candidate_pair_coverage": len(evaluated_pairs) / total_possible_pairs,
                "round_initial_objective": before, "round_final_objective": after,
                "round_improvement": before - after,
                "global_objective_before": before, "global_objective": after,
                "objective_improvement": before - after,
                "accepted_plan_count": len(plan_accepted),
                "accepted_remove_batch_count": len(batch_accepted),
                "accepted_edit_count": sum(operation_accepted.values()),
                "accepted_edit_sequences": [event["edit_sequence"] for event in accepted],
                "operation_accepted": {operation: operation_accepted[operation] for operation in OPERATIONS},
                "patience": config.patience, "final_stale": stale, "no_improvement_rounds": stale,
                "effective_num_agents": worker_count, "effective_top_k": config.top_k_plans,
                "num_workers": worker_count,
                "evaluations": evaluation_count(),
                "evaluations_per_round": evaluation_count() - evaluations_before,
                "elapsed_seconds": time.perf_counter() - round_started,
                "cache_hit_rate": hits / max(requests, 1),
                "evaluator": evaluator, "evaluator_loss_name": loss_name,
                "edge_count": current_degree_sum // 2,
                **nll_counts(),
                **device_statistics(),
                **batch_stats,
                **({"nll": current_loss} if evaluator == "query_fitted_transition" else (
                    {
                        "search_nll": round_search_loss,
                        "search_nll_before": snapshot.loss,
                        "search_nll_improvement": snapshot.loss - round_search_loss,
                        "selection_dynamics_loss": current_loss,
                        "selection_nll": current_loss,
                        "selection_nll_before": round_selection_loss_before,
                        "nll_improvement": round_selection_loss_before - current_loss,
                        "mean_degree": current_degree_sum / len(current),
                        "round_complete_candidate_count": sum(
                            record["complete_candidate_count"] for record in records
                        ),
                        "evaluated_candidate_count": evaluation_count() - evaluations_before,
                        "round_cache_hit_rate": (hits - hits_before) / max(requests - requests_before, 1),
                        "total_elapsed_seconds": time.perf_counter() - started,
                    }
                    if evaluator == "nodewise_local"
                    else {
                        "selection_dynamics_loss": current_loss, "selection_bce": current_loss,
                    }
                )),
            }
            search_history.append(row)
            if progress is not None:
                # Reporting/persistence only: its return value never affects acceptance.
                progress(row)

    final_reporting_before = evaluation_count()
    refined_search_loss = search.full_score(current)
    accepted_operations = Counter(edit["operation"] for event in edit_history for edit in event["edit_sequence"])
    requests = sum(scorer.requests for scorer in scorers)
    hits = sum(scorer.hits for scorer in scorers)
    final_degree_sum = initial_degree_sum + 2 * sum(
        int(edit["new"] is not None) - int(edit["old"] is not None)
        for event in edit_history for edit in event["edit_sequence"])
    counts = nll_counts()
    summary = {
        "configuration": asdict(config), "enabled_operations": list(config.enabled_operations),
        "incremental_nll_enabled": config.incremental_nll_enabled,
        **counts,
        **device_statistics(),
        "incremental_nll_evaluation_count": counts["incremental_nll_evaluations"],
        "full_nll_evaluation_count": counts["full_nll_evaluations"],
        "evaluator": evaluator, "evaluator_loss_name": loss_name,
        **({"initial_nll": initial_search_loss, "refined_nll": refined_search_loss}
           if evaluator == "query_fitted_transition" else (
               {
                   "initial_search_nll": initial_search_loss,
                   "refined_search_nll": refined_search_loss,
                   "initial_selection_nll": initial_selection_loss,
                   "refined_selection_nll": current_loss,
                   "initial_edge_count": initial_degree_sum // 2,
                   "refined_edge_count": final_degree_sum // 2,
               }
               if evaluator == "nodewise_local"
               else {
                   "initial_dynamics_bce": initial_search_loss, "refined_dynamics_bce": refined_search_loss,
                   "initial_selection_bce": initial_selection_loss, "refined_selection_bce": current_loss,
               }
           )),
        "total_windows": window_count, "window_count": window_count,
        "completed_windows": window_count, "window_coverage": 1.0,
        "completed_windows_per_round": [row["completed_windows"] for row in search_history],
        "window_coverage_per_round": [row["window_coverage"] for row in search_history],
        "completed_window_passes": completed_rounds, "full_window_coverage_completed": True,
        "first_full_window_coverage_round": 1,
        "total_possible_pairs": total_possible_pairs, "evaluated_candidate_pairs": len(evaluated_pairs),
        "candidate_pair_coverage": len(evaluated_pairs) / total_possible_pairs,
        "round_initial_objective": [row["round_initial_objective"] for row in search_history],
        "round_final_objective": [row["round_final_objective"] for row in search_history],
        "round_improvement": [row["round_improvement"] for row in search_history],
        "accepted_edits_per_round": [row["accepted_edit_count"] for row in search_history],
        "completed_rounds": completed_rounds, "patience": config.patience,
        "no_improvement_rounds": stale, "final_stale": stale, "stop_reason": "no_improvement",
        "initial_edge_density": initial_degree_sum / (len(initial) * (len(initial) - 1)),
        "refined_edge_density": final_degree_sum / (len(current) * (len(current) - 1)),
        "initial_mean_degree": initial_degree_sum / len(initial),
        "refined_mean_degree": final_degree_sum / len(current),
        "initial_global_objective": initial_objective,
        "refined_global_objective": objective(current_loss, final_degree_sum / len(current), config.lambda_sparse),
        "global_objective_improvement": initial_objective - objective(
            current_loss, final_degree_sum / len(current), config.lambda_sparse),
        "operation_pool_size": {op: pool_sizes[op] for op in OPERATIONS},
        "operation_expanded": {op: expanded_operations[op] for op in OPERATIONS},
        "operation_evaluated": {op: evaluated_operations[op] for op in OPERATIONS},
        "operation_attempts": {op: attempts[op] for op in OPERATIONS},
        "operation_accepted": {op: accepted_operations[op] for op in OPERATIONS},
        "agent_returned_plans": {str(i): returned_counts[i] for i in range(worker_count)},
        "agent_accepted_plans": {str(i): accepted_counts[i] for i in range(worker_count)},
        "candidate_count": sum(record["complete_candidate_count"] for row in agent_history for record in row["agents"]),
        "remove_batch_size": config.remove_batch_size,
        **dict(remove_totals),
        "remove_batch_size_distribution": dict(remove_sizes),
        "remove_batch_nll_delta": remove_nll_deltas,
        "remove_batch_history": remove_history,
        "cache_requests": requests, "cache_hits": hits, "cache_hit_rate": hits / max(requests, 1),
        "total_evaluations": evaluation_count(),
        "initial_evaluations": initial_evaluations,
        "final_reporting_evaluations": evaluation_count() - final_reporting_before,
        "local_candidate_evaluations": sum(scorer.evaluations for scorer in worker_scorers),
        "local_search_evaluations": sum(scorer.evaluations for scorer in worker_scorers),
        "global_selection_evaluations": selector.evaluations,
        "selection_evaluations": selector.evaluations, "search_context_evaluations": search.evaluations,
        "evaluations_per_round": [row["evaluations_per_round"] for row in search_history],
        "elapsed_seconds_per_round": [row["elapsed_seconds"] for row in search_history],
        "effective_num_agents": worker_count, "effective_top_k": config.top_k_plans,
        "num_workers": worker_count,
        "evaluation_count_semantics": "Counts only; no Stage-2 limit. Includes contexts, local candidates, joint removal scores, full global evaluations and final reporting. Sum(evaluations_per_round) + initial_evaluations + final_reporting_evaluations = total_evaluations. Cache hits do not count.",
        "pair_coverage_semantics": "Unique pairs participating in successfully scored local candidates, including cache hits; independent from full-window scheduling coverage.",
        "operation_count_semantics": "Attempts include local expansion and rollout requests, including cache hits. Evaluated counts uncached local scoring by appended operation. Accepted counts edits actually committed by removal batches or complete plans.",
        "operation_expansion_semantics": "Pool sizes sum lazily initialized tree pools; root pool sizes are recorded per window. Expanded counts tree children, excluding rollout and STOP.",
        "remove_batch_semantics": "Pure REMOVE plans contribute unique edges. Batch deltas are joint candidate-minus-current losses. Rejected parent batches may contain later accepted children; rejected edges count terminal singleton failures.",
        "routing": routing_statistics,
        "ownership": "Each pair belongs to its first containing window; worker IDs only identify scorer owners.",
        "total_search_seconds": time.perf_counter() - started,
    }
    summary["search_seconds"] = summary["total_search_seconds"]
    return {
        "initial_adjacency": initial.detach().cpu(), "refined_adjacency": current.detach().cpu(),
        "search_history": search_history, "agent_history": agent_history,
        "global_selection_history": global_history, "edit_history": edit_history, "summary": summary,
    }
