# Licensed under the MIT License.

"""Repair verified plans after directed topology changes."""

from collections import Counter
from dataclasses import dataclass
from typing import Literal

from .check import validate
from .exact import DEFAULT_EXACT_TIMEOUT_MS, _budget_ms, _exact_deadline, _ExactUnproved
from .isomorphism import (
    DEFAULT_ISOMORPHISM_STATES,
    find_topology_isomorphism,
    transplant_plan,
)
from .model import Collective, CustomRequest, Plan, Topology, Transfer, _integer
from .planner import _Builder, _Routes, _Value
from .replan_exact import ReplanProof, _optimize_copy_suffix
from .replan_ordered import _optimize_ordered_suffix

DEFAULT_MAX_EXTRA_TRANSFERS = 65_536
_PROVED_BUDGET_FAILURES = {"extra-transfer-budget", "round-budget", "suffix-budget"}


@dataclass(frozen=True, slots=True)
class ReplanConflict:
    """The first original transfer that violates the replacement topology."""

    round_index: int
    operation_index: int
    edge: tuple[int, int]
    reason: Literal["missing-link", "link-capacity", "shared-capacity"]
    used: int | None = None
    limit: int | None = None
    group: str | None = None


class ReplanFailure(ValueError):
    """A deterministic repair blocker, with a rank-pair witness when applicable."""

    def __init__(
        self,
        reason: str,
        message: str,
        *,
        edge: tuple[int, int] | None = None,
        round_index: int | None = None,
        operation_index: int | None = None,
    ):
        super().__init__(message)
        self.reason = reason
        self.edge = edge
        self.round_index = round_index
        self.operation_index = operation_index


@dataclass(frozen=True, slots=True)
class ReplanPrefixFit:
    """The initial retention bound and any longer prefixes ruled out by proof."""

    maximum_candidate: int
    rejected: tuple[tuple[int, str], ...] = ()


@dataclass(frozen=True, slots=True)
class ReplanResult:
    """A validated plan and the extent of the changes needed to repair it."""

    plan: Plan
    mode: Literal["unchanged", "relabeled", "repaired", "optimized"]
    preserved_rounds: int
    rank_mapping: tuple[int, ...]
    rerouted_transfers: int = 0
    extra_transfers: int = 0
    first_conflict: ReplanConflict | None = None
    optimality: ReplanProof | None = None
    prefix_fit: ReplanPrefixFit | None = None


def _first_conflict(plan, target):
    capacity = {(link.source, link.target): link.capacity for link in target.links}
    by_link = target.groups_by_link()
    for round_index, operations in enumerate(plan.rounds):
        links, pools = Counter(), Counter()
        for operation_index, operation in enumerate(operations):
            if not isinstance(operation, Transfer):
                continue
            edge = operation.source.rank, operation.target.rank
            if edge not in capacity:
                return ReplanConflict(
                    round_index, operation_index, edge, "missing-link"
                )
            links[edge] += 1
            if links[edge] > capacity[edge]:
                return ReplanConflict(
                    round_index,
                    operation_index,
                    edge,
                    "link-capacity",
                    links[edge],
                    capacity[edge],
                )
            for group in by_link[edge]:
                pools[group.name] += 1
                if pools[group.name] > group.capacity:
                    return ReplanConflict(
                        round_index,
                        operation_index,
                        edge,
                        "shared-capacity",
                        pools[group.name],
                        group.capacity,
                        group.name,
                    )
    return None


def _routes(topology):
    # Positive weights make any shortest route simple, so a difference of
    # one hop outweighs every possible cost difference on a simple path.
    largest_cost = max((link.cost for link in topology.links), default=0)
    hop_weight = largest_cost * (topology.ranks - 1) + 1
    weights = {
        (link.source, link.target): hop_weight + link.cost for link in topology.links
    }
    return _Routes(topology, weights)


def _unreachable_output(source, target):
    raise ReplanFailure(
        "output-unreachable",
        f"original input rank {source} cannot reach required output rank {target}",
        edge=(source, target),
    )


def _has_sum_outputs(request, ranks):
    if isinstance(request, CustomRequest):
        return any(
            len(sources) > 1 for row in request.output_sources for sources in row
        )
    return ranks > 1 and request.collective in (
        Collective.ALLREDUCE,
        Collective.REDUCE_SCATTER,
    )


def _check_output_reachability(request, routes):
    if isinstance(request, CustomRequest):
        for target, row in enumerate(request.output_sources):
            needed = {slot.rank for output in row for slot in output} - {target}
            if needed:
                reached = set(
                    routes.tree(target, reverse=True, require_all=False).order
                )
                missing = needed - reached
                if missing:
                    _unreachable_output(min(missing), target)
        return

    root = request.root if request.root is not None else 0
    all_ranks = set(range(routes.ranks))
    missing = all_ranks.difference(routes.tree(root, require_all=False).order)
    if missing:
        _unreachable_output(root, min(missing))
    if request.root is None:
        # For these stock collectives, every rank's input must reach every
        # rank's outputs. A forward and reverse walk suffice to prove that.
        missing = all_ranks.difference(
            routes.tree(root, reverse=True, require_all=False).order
        )
        if missing:
            _unreachable_output(min(missing), root)


def _alternate_paths(plan, routes, available, prefix, maximum):
    paths = {}
    rerouted = extra = 0
    for round_index, operations in enumerate(plan.rounds[prefix:], prefix):
        for operation_index, operation in enumerate(operations):
            if not isinstance(operation, Transfer):
                continue
            source, target = operation.source.rank, operation.target.rank
            edge = source, target
            if edge in available:
                continue
            if edge not in paths:
                tree = routes.tree(source, require_all=False)
                if target not in tree.parent:
                    raise ReplanFailure(
                        "transfer-unreachable",
                        f"round {round_index} original handoff {source}->{target} has no directed route",
                        edge=edge,
                        round_index=round_index,
                        operation_index=operation_index,
                    )
                paths[edge] = tuple(tree.path_to(target))
            rerouted += 1
            extra += len(paths[edge]) - 1
            if extra > maximum:
                raise ReplanFailure(
                    "extra-transfer-budget",
                    f"repair needs more than {maximum} extra transfers",
                    edge=edge,
                    round_index=round_index,
                    operation_index=operation_index,
                )
    return paths, rerouted, extra


def _check_round_budget(round_index, maximum):
    if maximum is not None and round_index >= maximum:
        raise ReplanFailure(
            "round-budget",
            f"plan cannot preserve its phases within {maximum} rounds",
            round_index=round_index,
        )


def _transfer(builder, operation, first_round, maximum):
    budgets = builder.budgets[operation.source.rank, operation.target.rank]
    round_index = max(first_round, *(budget.first_free for budget in budgets))
    while True:
        _check_round_budget(round_index, maximum)
        if not any(budget.full(round_index) for budget in budgets):
            break
        round_index += 1
    for budget in budgets:
        budget.reserve(round_index)
    return builder._append(round_index, operation)


def _repair_suffix(plan, target, prefix, paths, maximum):
    builder = _Builder(target, plan.request)
    builder.rounds = [
        list(row) if index < prefix else [] for index, row in enumerate(plan.rounds)
    ]
    ready = {}
    for index, operations in enumerate(plan.rounds):
        for operation in operations:
            original = operation.target
            builder.next_slot[original.rank] = max(
                builder.next_slot[original.rank],
                original.index + 1,
            )
            if index >= prefix:
                continue
            ready[original] = index + 1
            if isinstance(operation, Transfer):
                for budget in builder.budgets[operation.source.rank, original.rank]:
                    budget.reserve(index)

    for index, operations in enumerate(plan.rounds[prefix:], prefix):
        for operation in operations:
            if isinstance(operation, Transfer):
                source = _Value(operation.source, ready.get(operation.source, 0))
                original = operation.target
                for peer in paths.get(
                    (source.slot.rank, original.rank), (original.rank,)
                ):
                    destination = (
                        original if peer == original.rank else builder._reserve(peer)
                    )
                    source = _transfer(
                        builder,
                        Transfer(source.slot, destination),
                        max(index, source.ready),
                        maximum,
                    )
                ready[original] = source.ready
            else:
                round_index = max(
                    index, *(ready.get(source, 0) for source in operation.sources)
                )
                _check_round_budget(round_index, maximum)
                ready[operation.target] = builder._append(round_index, operation).ready
    result = Plan(target, plan.request, builder.rounds, plan.outputs)
    validate(result)
    return result


def _find_exact_repair(
    plan, target, prefix, *, max_extra_transfers, max_rounds, deadline, fit_prefix
):
    send_counts = tuple(
        sum(isinstance(op, Transfer) for op in row) for row in plan.rounds
    )
    original_sends = sum(send_counts[prefix:])
    optimize = (
        _optimize_ordered_suffix
        if _has_sum_outputs(plan.request, target.ranks)
        else _optimize_copy_suffix
    )
    rejected = []
    candidates = range(prefix, -1, -1) if fit_prefix else (prefix,)
    for candidate in candidates:
        _check_round_budget(candidate - 1, max_rounds)
        try:
            _budget_ms(deadline)
            result, proof = optimize(
                plan,
                target,
                candidate,
                transfer_cap=original_sends + max_extra_transfers,
                max_rounds=max_rounds,
                deadline=deadline,
            )
        except _ExactUnproved as error:
            if fit_prefix and candidate > 0 and error.reason in _PROVED_BUDGET_FAILURES:
                rejected.append((candidate, error.reason))
                original_sends += send_counts[candidate - 1]
                continue
            reason = error.reason
            if reason not in {"extra-transfer-budget", "round-budget"}:
                reason = f"exact-{reason}"
            raise ReplanFailure(reason, str(error)) from error
        retention = ReplanPrefixFit(prefix, tuple(rejected)) if fit_prefix else None
        return (
            result,
            proof,
            candidate,
            max(0, proof.suffix_transfers - original_sends),
            retention,
        )


def replan_collective(
    plan: Plan,
    target: Topology,
    *,
    allow_relabel: bool = False,
    max_extra_transfers: int = DEFAULT_MAX_EXTRA_TRANSFERS,
    max_rounds: int | None = None,
    max_isomorphism_states: int = DEFAULT_ISOMORPHISM_STATES,
    exact_suffix: bool = False,
    preserve_rounds: int | None = None,
    fit_prefix: bool = False,
    timeout_ms: int | None = None,
) -> ReplanResult:
    """Repair unavailable links and changed budgets while retaining valid phases.

    By default rank IDs still represent the same inputs and outputs. A caller
    can permit exact topology relabeling and use the returned rank mapping
    to move inputs and result order together.

    Repair retains the longest feasible round prefix and every original
    operation's target slot. Unavailable transfers take the fewest directed
    hops, with link cost breaking ties. The remainder may start later under
    the new capacity limits. Original phases are lower bounds on their work.

    With `exact_suffix`, keep the same executable prefix and search from its
    resident values for a minimum-transfer suffix, breaking ties by rounds.
    It preserves each output's original ordered reduction expression and
    can assign new suffix slots. Supply `preserve_rounds` to retain a shorter
    executable prefix and reconsider the released operations.
    With `fit_prefix`, find the longest prefix that leaves a feasible suffix
    within both budgets, using one deadline for the complete search.
    """
    if not isinstance(plan, Plan) or not isinstance(target, Topology):
        raise ValueError("replanning requires a Plan and a replacement Topology")
    if plan.topology.ranks != target.ranks:
        raise ValueError("replanning requires the same rank count")
    if type(allow_relabel) is not bool:
        raise ValueError("allow_relabel must be a Boolean")
    if type(exact_suffix) is not bool:
        raise ValueError("exact_suffix must be a Boolean")
    if type(fit_prefix) is not bool:
        raise ValueError("fit_prefix must be a Boolean")
    if fit_prefix and (not exact_suffix or max_rounds is None):
        raise ValueError("fit_prefix requires exact_suffix and max_rounds")
    if fit_prefix and preserve_rounds is not None:
        raise ValueError("fit_prefix and preserve_rounds are mutually exclusive")
    if timeout_ms is not None and not exact_suffix:
        raise ValueError("timeout_ms requires exact_suffix")
    if preserve_rounds is not None:
        _integer(preserve_rounds, "preserved rounds", 0)
        if not exact_suffix:
            raise ValueError("preserve_rounds requires exact_suffix")
        if preserve_rounds > len(plan.rounds):
            raise ValueError("preserved rounds exceed the original schedule length")
    deadline = (
        _exact_deadline(DEFAULT_EXACT_TIMEOUT_MS if timeout_ms is None else timeout_ms)
        if exact_suffix
        else None
    )
    _integer(max_extra_transfers, "extra transfer budget", 0)
    _integer(max_isomorphism_states, "isomorphism state budget", 1)
    if max_rounds is not None:
        _integer(max_rounds, "round budget", 0)
    if not exact_suffix:
        _check_round_budget(len(plan.rounds) - 1, max_rounds)
    validate(plan)

    ranks = target.ranks
    identity = tuple(range(ranks))
    mapping = identity
    conflict = _first_conflict(plan, target)
    prefix_limit = len(plan.rounds) if conflict is None else conflict.round_index
    if (
        conflict is not None
        and allow_relabel
        and (
            preserve_rounds is not None
            or fit_prefix
            or max_rounds is None
            or len(plan.rounds) <= max_rounds
        )
    ):
        match = find_topology_isomorphism(
            plan.topology,
            target,
            max_states=max_isomorphism_states,
        )
        if match.mapping is not None:
            mapping = match.mapping
            plan = transplant_plan(plan, target, mapping)
            prefix_limit = len(plan.rounds)
    prefix = prefix_limit if preserve_rounds is None else preserve_rounds
    if prefix > prefix_limit:
        assert conflict is not None
        raise ReplanFailure(
            "prefix-conflict",
            f"cannot preserve {prefix} rounds on the replacement topology; only {prefix_limit} are executable",
            edge=conflict.edge,
            round_index=conflict.round_index,
            operation_index=conflict.operation_index,
        )
    if fit_prefix:
        prefix = min(prefix, max_rounds)
    if prefix == len(plan.rounds):
        _check_round_budget(prefix - 1, max_rounds)
        result = Plan(target, plan.request, plan.rounds, plan.outputs)
        validate(result)
        return ReplanResult(
            result,
            "unchanged" if mapping == identity else "relabeled",
            prefix,
            mapping,
            first_conflict=conflict,
            prefix_fit=ReplanPrefixFit(prefix) if fit_prefix else None,
        )

    routes = _routes(target)
    _check_output_reachability(plan.request, routes)
    if deadline is not None:
        result, proof, prefix, extra, retention = _find_exact_repair(
            plan,
            target,
            prefix,
            max_extra_transfers=max_extra_transfers,
            max_rounds=max_rounds,
            deadline=deadline,
            fit_prefix=fit_prefix,
        )
        return ReplanResult(
            result,
            "optimized",
            prefix,
            mapping,
            extra_transfers=extra,
            first_conflict=conflict,
            optimality=proof,
            prefix_fit=retention,
        )
    available = {(link.source, link.target) for link in target.links}
    paths, rerouted, extra = _alternate_paths(
        plan, routes, available, prefix, max_extra_transfers
    )
    result = _repair_suffix(plan, target, prefix, paths, max_rounds)
    return ReplanResult(result, "repaired", prefix, identity, rerouted, extra, conflict)
