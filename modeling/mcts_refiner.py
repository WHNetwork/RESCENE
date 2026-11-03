"""Frozen discrete dynamics, window-local UCT proposals and global beam search.

Only observations and an initial graph enter search; structural labels are never
accepted by this module. Logical parallel workers read one immutable snapshot.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from itertools import combinations
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from modeling.dynamics_discrete_markov import SharedDiscreteMarkovGCN
from modeling.multiscale_initializer import build_full_coverage_windows


Edge = tuple[int, int]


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


def graph_key(adjacency: torch.Tensor) -> bytes:
    # Direct binary structure identity, not a probabilistic fingerprint.
    values = adjacency.detach().to(device="cpu", dtype=torch.uint8).numpy()
    return np.packbits(values[np.triu_indices(len(values), 1)]).tobytes()


@dataclass(frozen=True, order=True)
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


def apply_edit(adjacency: torch.Tensor, edit: Edit, window=None) -> torch.Tensor:
    """Atomic global edit; reject stale operations and overlapping conflicts."""
    for edge, required in ((edit.old, 1), (edit.new, 0)):
        if edge is None:
            continue
        if edge[1] >= len(adjacency) or (window is not None and not set(edge) <= set(window)):
            raise ValueError("edit outside window or graph")
        if int(adjacency[edge[0], edge[1]]) != required:
            raise ValueError("edit conflicts with current structure")
    result = adjacency.clone()
    for edge, value in ((edit.old, 0), (edit.new, 1)):
        if edge is not None:
            result[edge[0], edge[1]] = result[edge[1], edge[0]] = value
    return result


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


@dataclass
class PreparedScore:
    adjacency: torch.Tensor
    aggregate: torch.Tensor
    degree: torch.Tensor
    losses: torch.Tensor
    bce: float


class BudgetExhausted(Exception):
    pass


class IncrementalDynamicsScorer:
    """Exact one-hop endpoint updates using cached encodings and aggregation.

    Scalar cache keys include the complete candidate global graph. Tensor caches
    are scoped to a prepared parent, so beam states never share stale gains.
    The budget counts uncached candidate graph evaluations, including beam trials.
    Full parent preparation and selection evaluations are reported separately.
    """
    @torch.no_grad()
    def __init__(self, model: SharedDiscreteMarkovGCN, query: torch.Tensor,
                 max_evaluations: int | None = None):
        self.model = model.eval().requires_grad_(False)
        self.current = query[:, :, :-1].permute(0, 2, 1, 3).contiguous()
        self.targets = query[:, :, 1:, 0].permute(0, 2, 1).contiguous()
        self.encoded = model.node_encoder(self.current)
        self.max_evaluations = max_evaluations
        self.cache: dict[bytes, float] = {}
        self.requests = self.hits = self.evaluations = self.preparations = 0

    @torch.no_grad()
    def _losses(self, nodes, aggregate, degree):
        own = self.encoded[:, :, nodes]
        degrees = degree.view(1, 1, -1, 1).expand(*own.shape[:-1], 1)
        logits = self.model.output_mlp(torch.cat((own, aggregate, degrees), -1)).squeeze(-1)
        return F.binary_cross_entropy_with_logits(logits, self.targets[:, :, nodes], reduction="none").double().sum((0, 1))

    @torch.no_grad()
    def prepare(self, adjacency: torch.Tensor) -> PreparedScore:
        aggregate = torch.einsum("ij,rtjh->rtih", adjacency, self.encoded)
        degree = adjacency.sum(1)
        losses = self._losses(list(range(len(adjacency))), aggregate, degree)
        bce = float(losses.sum() / self.targets.numel())
        self.preparations += 1
        return PreparedScore(adjacency, aggregate, degree, losses, bce)

    @torch.no_grad()
    def full_score(self, adjacency: torch.Tensor) -> float:
        logits = self.model(self.current, adjacency)
        return float(F.binary_cross_entropy_with_logits(logits, self.targets))

    @torch.no_grad()
    def score(self, parent: PreparedScore, candidate: torch.Tensor) -> float:
        self.requests += 1
        key = graph_key(candidate)
        if key in self.cache:
            self.hits += 1
            return self.cache[key]
        if self.max_evaluations is not None and self.evaluations >= self.max_evaluations:
            raise BudgetExhausted
        delta = candidate - parent.adjacency
        nodes = torch.nonzero(delta.any(1), as_tuple=False).flatten()
        if not len(nodes):
            return parent.bce
        # Joint edits include the union of affected rows exactly once. The
        # unchanged global neighbors still contribute through parent.aggregate.
        aggregate = parent.aggregate[:, :, nodes] + torch.einsum("ij,rtjh->rtih", delta[nodes], self.encoded)
        degree = parent.degree[nodes] + delta[nodes].sum(1)
        losses = self._losses(nodes, aggregate, degree)
        value = parent.bce + float((losses - parent.losses[nodes]).sum() / self.targets.numel())
        self.cache[key] = value
        self.evaluations += 1
        return value


@dataclass
class SearchConfig:
    searchers: int = 4
    top_k: int = 5
    beam_width: int = 4
    simulations: int = 64
    exploration: float = 1.0
    widening: float = 1.5
    replacement_candidates: int = 2
    max_rounds: int = 200
    patience: int = 20
    coverage_passes: int = 1
    max_evaluations: int = 20000
    sparsity: float = 0.0
    seed: int = 42
    method: str = "mcts"

    def __post_init__(self):
        for name in ("searchers", "top_k", "beam_width", "simulations", "max_rounds", "patience", "coverage_passes", "max_evaluations"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.method not in ("mcts", "enumerate") or min(self.exploration, self.sparsity, self.replacement_candidates) < 0 or self.widening <= 0:
            raise ValueError("invalid search parameters")


def objective(bce: float, adjacency: torch.Tensor, sparsity: float) -> float:
    return bce + sparsity * float(adjacency.sum() / 2)


def window_actions(adjacency, window, rng, replacements):
    existing, missing = [], []
    for edge in combinations(sorted(window), 2):
        (existing if adjacency[edge[0], edge[1]] else missing).append(edge)
    actions = [Edit("REMOVE", old=edge) for edge in existing]
    actions += [Edit("ADD", new=edge) for edge in missing]
    # A bounded replacement subset avoids materializing the full E*(190-E)
    # cross product. The same seeded proposal space is used by enumeration.
    for edge in missing:
        if existing and replacements:
            for index in rng.choice(len(existing), min(replacements, len(existing)), replace=False):
                actions.append(Edit("REPLACE", old=existing[int(index)], new=edge))
    return actions


@dataclass
class UCTNode:
    untried: list[int]
    children: dict[int, UCTNode] = field(default_factory=dict)
    visits: int = 0
    value_sum: float = 0.0


def local_search(snapshot: PreparedScore, window, scorer, config, rng):
    """UCT: root -> global anchor -> complete binary edit; cached leaf rewards.

    Progressive widening and reward-range normalization follow ITZY GraphTest.
    Workers return proposals only, never commit edits to their shared snapshot.
    """
    actions = window_actions(snapshot.adjacency, window, rng, config.replacement_candidates)
    candidates = {}
    attempts = Counter()
    base = objective(snapshot.bce, snapshot.adjacency, config.sparsity)

    def evaluate(index):
        edit = actions[index]
        candidate = apply_edit(snapshot.adjacency, edit, window)
        attempts[edit.operation] += 1
        bce = scorer.score(snapshot, candidate)
        reward = base - objective(bce, candidate, config.sparsity)
        candidates[edit] = reward
        return reward

    if config.method == "enumerate":
        # Seeded exhaustive ordering, truncated at the same per-window
        # number of distinct candidate evaluations available to MCTS.
        for index in rng.permutation(len(actions))[:config.simulations]:
            try:
                evaluate(index)
            except BudgetExhausted:
                break
    else:
        groups = {}
        for index, edit in enumerate(actions):
            anchor = (edit.new or edit.old)[0]
            groups.setdefault(anchor, []).append(index)
        root = UCTNode(list(groups))
        rng.shuffle(root.untried)
        low, high = math.inf, -math.inf
        for _ in range(config.simulations):
            node, path = root, [root]
            leaf = None
            for depth in range(2):
                width = max(1, math.ceil(config.widening * math.sqrt(node.visits + 1)))
                if node.untried and len(node.children) < width:
                    action = node.untried.pop()
                    untried = list(groups[action]) if depth == 0 else []
                    rng.shuffle(untried)
                    child = UCTNode(untried)
                    node.children[action] = child
                else:
                    scale = max(high - low, 1e-8)
                    action, child = max(node.children.items(), key=lambda pair:
                        pair[1].value_sum / max(pair[1].visits, 1) / scale
                        + config.exploration * math.sqrt(math.log(node.visits + 1) / max(pair[1].visits, 1)))
                node = child
                path.append(node)
                if depth == 1:
                    leaf = action
            try:
                reward = evaluate(leaf)
            except BudgetExhausted:
                break
            low, high = min(low, reward), max(high, reward)
            for node in path:
                node.visits += 1
                node.value_sum += reward
    ranked = sorted(candidates, key=lambda edit: (-candidates[edit], repr(edit)))[:config.top_k]
    return ranked, {"window": list(window), "candidate_count": len(candidates),
                    "attempts": dict(attempts), "proposals": [asdict(edit) for edit in ranked]}


@dataclass
class BeamState:
    adjacency: torch.Tensor
    history: list[dict]
    bce: float
    score: float


def deduplicate_beam(states: list[BeamState], width: int) -> list[BeamState]:
    unique = {}
    for state in states:
        key = graph_key(state.adjacency)
        if key not in unique or state.score < unique[key].score:
            unique[key] = state
    return sorted(unique.values(), key=lambda state: (state.score, len(state.history), graph_key(state.adjacency)))[:width]


def expand_beam(beam, proposals, window, scorer, config, round_number):
    candidates = list(beam)  # Always include every no-edit parent before pruning.
    conflicts = attempts = 0
    for state in beam:
        parent = scorer.prepare(state.adjacency)
        for edit in dict.fromkeys(proposals):
            try:
                adjacency = apply_edit(state.adjacency, edit, window)
            except ValueError:
                conflicts += 1
                continue
            attempts += 1
            try:
                bce = scorer.score(parent, adjacency)
            except BudgetExhausted:
                continue
            event = {"round": round_number, "window": list(window), **asdict(edit)}
            candidates.append(BeamState(adjacency, state.history + [event], bce,
                                        objective(bce, adjacency, config.sparsity)))
    return deduplicate_beam(candidates, config.beam_width), conflicts, attempts


def refine_graph(model, initial, routing_scores, search_query, selection_query,
                 config: SearchConfig, progress=None):
    """Search without access to independent trajectories or ground-truth edges."""
    started = time.perf_counter()
    validate_adjacency(initial)
    windows, _, routing_statistics = build_full_coverage_windows(routing_scores, 20)
    scorer = IncrementalDynamicsScorer(model, search_query, config.max_evaluations)
    selector = IncrementalDynamicsScorer(model, selection_query)
    prepared = scorer.prepare(initial)
    beam = [BeamState(initial.clone(), [], prepared.bce, objective(prepared.bce, initial, config.sparsity))]
    best = beam[0]
    best_selection = selector.full_score(initial)
    selection_cache = {graph_key(initial): best_selection}
    best_round = stale = cursor = 0
    covered = torch.zeros_like(initial, dtype=torch.bool)
    history, beam_history = [], []
    attempts, beam_attempts = Counter(), 0
    candidate_count = conflicts = 0
    rng = np.random.default_rng(config.seed)
    stop_reason = "max_rounds"
    for round_number in range(1, config.max_rounds + 1):
        batch = windows[cursor:cursor + config.searchers]
        # All searchers read the same round-start graph, including overlapping windows.
        snapshot = scorer.prepare(beam[0].adjacency)
        collected, records = [], []
        for window in batch:
            proposals, record = local_search(snapshot, window, scorer, config, rng)
            collected.append((window, proposals))
            records.append(record)
            attempts.update(record["attempts"])
            candidate_count += record["candidate_count"]
            indices = torch.tensor(window, device=initial.device)
            covered[indices[:, None], indices[None, :]] = True
        # Sequential window expansion forms multi-edit combinations. Repeated or
        # conflicting edits from overlapping workers are rejected on each parent.
        seen_proposals = set()
        for window, proposals in collected:
            proposals = [edit for edit in proposals if edit not in seen_proposals]
            seen_proposals.update(proposals)
            beam, rejected, tried = expand_beam(beam, proposals, window, scorer, config, round_number)
            conflicts += rejected
            beam_attempts += tried
        improved = False
        for state in beam:
            key = graph_key(state.adjacency)
            if key not in selection_cache:
                selection_cache[key] = selector.full_score(state.adjacency)
            value = selection_cache[key]
            if value < best_selection - 1e-12:
                best, best_selection, best_round = state, value, round_number
                improved = True
        stale = 0 if improved else stale + 1
        cursor += len(batch)
        upper = torch.triu_indices(len(initial), len(initial), 1, device=initial.device)
        coverage = float(covered[upper[0], upper[1]].float().mean())
        row = {"round": round_number, "windows": records, "beam_best_score": beam[0].score,
               "beam_best_bce": beam[0].bce, "best_selection_bce": best_selection,
               "pair_coverage": coverage, "evaluations": scorer.evaluations,
               "best_edit_history": beam[0].history, "no_improvement_rounds": stale}
        history.append(row)
        beam_history.append({"round": round_number, "states": [
            {"adjacency": state.adjacency.detach().cpu().to(torch.uint8),
             "bce": state.bce, "score": state.score, "edit_history": state.history} for state in beam]})
        if progress:
            progress(row)
        complete_pass = cursor >= len(windows)
        if scorer.evaluations >= config.max_evaluations:
            stop_reason = "evaluation_budget"
            break
        if coverage == 1.0 and stale >= config.patience:
            stop_reason = "no_improvement"
            break
        if complete_pass:
            # Explicit pass counter is independent of the final partial worker batch.
            completed_passes = sum(len(row["windows"]) for row in history) // len(windows)
            if completed_passes >= config.coverage_passes:
                stop_reason = "window_coverage"
                break
            cursor = 0
    accepted = Counter(event["operation"] for event in best.history)
    summary = {"configuration": asdict(config), "initial_dynamics_bce": prepared.bce,
               "refined_dynamics_bce": best.bce, "initial_selection_bce": selection_cache[graph_key(initial)],
               "refined_selection_bce": best_selection, "selected_round": best_round,
               "operation_attempts": {op: attempts[op] for op in ("ADD", "REMOVE", "REPLACE")},
               "operation_accepted": {op: accepted[op] for op in ("ADD", "REMOVE", "REPLACE")},
               "beam_trials": beam_attempts, "conflicts_rejected": conflicts,
               "beam_best_scores": [row["beam_best_score"] for row in history],
               "window_coverage": len({tuple(record["window"]) for row in history for record in row["windows"]}) / len(windows),
               "pair_coverage": history[-1]["pair_coverage"], "routing": routing_statistics,
               "candidate_count": candidate_count, "cache_hits": scorer.hits, "cache_requests": scorer.requests,
               "cache_hit_rate": scorer.hits / max(scorer.requests, 1), "candidate_evaluations": scorer.evaluations,
               "parent_preparations": scorer.preparations, "selection_evaluations": len(selection_cache),
               "operation_count_semantics": "Attempts count local candidate scoring requests, including cache hits; accepted counts operations in the final selection trajectory's edit history. Beam trials are reported separately.",
               "stop_reason": stop_reason, "search_seconds": time.perf_counter() - started}
    return {"initial_adjacency": initial.detach().cpu(), "refined_adjacency": best.adjacency.detach().cpu(),
            "search_history": history, "beam_history": beam_history, "edit_history": best.history, "summary": summary}
