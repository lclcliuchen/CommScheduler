# Licensed under the MIT License.

"""Synthesize hierarchical sums by composing host-local provenance."""

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import chain, combinations

from . import exact
from .bounds import _Work, _WorkLimit
from .check import validate
from .hierarchy import RankGroup, _partition
from .model import Collective, Plan, Request, Slot, Topology, Transfer, _integer

DEFAULT_HIERARCHICAL_WORK_ITEMS = 250_000
_SUMS = (Collective.ALLREDUCE, Collective.REDUCE_SCATTER)


@dataclass(frozen=True, slots=True)
class FabricHandoff:
    """A verified cross-host transfer of one lane and its contributor ranks."""

    round: int
    source: int
    target: int
    lane: int
    contributors: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class HierarchicalReduction:
    """A minimum-round plan and bounds on its cross-host transmissions."""

    plan: Plan
    handoffs: tuple[FabricHandoff, ...]
    fabric_lower_bound: int
    stop_reason: str | None = None

    @property
    def status(self) -> str:
        return (
            "optimal"
            if len(self.handoffs) == self.fabric_lower_bound
            else "fabric-unproved"
        )


class HierarchicalSearchError(ValueError):
    """The search ended before it could produce a minimum-round plan."""

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


def _problem(topology, request, groups):
    if not isinstance(request, Request) or request.collective not in _SUMS:
        raise ValueError("exact hierarchy supports allreduce and reduce-scatter")
    groups = tuple(groups)
    owners = _partition(topology, groups)
    if len(groups) < 2:
        raise ValueError("exact hierarchy requires at least two rank groups")
    return groups, owners


def _whole_hosts(ranks, groups):
    return all(ranks.isdisjoint(group) or group <= ranks for group in groups)


def validate_hierarchical_reduction(
    plan: Plan, groups: Iterable[RankGroup]
) -> tuple[FabricHandoff, ...]:
    """Verify the Plan and replay the host and contributor rules independently."""
    groups, owners = _problem(plan.topology, plan.request, groups)
    members = tuple(frozenset(group.members) for group in groups)
    validate(plan)
    inputs = plan.request.input_count(plan.topology.ranks, 0)
    values = {
        Slot(rank, lane): (lane, frozenset((rank,)))
        for rank in range(plan.topology.ranks)
        for lane in range(inputs)
    }
    handoffs = []
    for step, operations in enumerate(plan.rounds):
        pending = {}
        for operation in operations:
            target = operation.target.rank
            if isinstance(operation, Transfer):
                source = operation.source.rank
                lane, origins = values[operation.source]
                if owners[source] != owners[target]:
                    if not _whole_hosts(origins, members):
                        raise ValueError(
                            f"round {step} fabric transfer carries a partial host sum"
                        )
                    handoffs.append(
                        FabricHandoff(
                            step, source, target, lane, tuple(sorted(origins))
                        )
                    )
            else:
                parts = tuple(values[source] for source in operation.sources)
                lane = parts[0][0]
                origins = frozenset.union(*(ranks for _, ranks in parts))
                if any(source_lane != lane for source_lane, _ in parts) or len(
                    origins
                ) != sum(len(ranks) for _, ranks in parts):
                    raise ValueError(
                        f"round {step} combines different lanes or repeated contributors"
                    )
                contributors = {owners[rank] for rank in origins}
                if len(contributors) == 1:
                    if owners[target] not in contributors:
                        raise ValueError(
                            f"round {step} forms a local host sum outside its host"
                        )
                elif any(not _whole_hosts(ranks, members) for _, ranks in parts):
                    raise ValueError(
                        f"round {step} combines incomplete host sums across hosts"
                    )
            pending[operation.target] = (lane, origins)
        values.update(pending)
    return tuple(handoffs)


def _subsets(items, stop):
    return chain.from_iterable(combinations(items, size) for size in range(1, stop))


def _union(parts):
    return tuple(sorted(chain.from_iterable(parts)))


def _shapes(groups, deadline):
    # Single-host sums use individual ranks as units. A cross-host sum uses
    # whole hosts as units, so its reduction choices never split a host.
    members = tuple(group.members for group in groups)
    shapes = {}
    transferable = set(members)
    for host in members:
        exact._budget_ms(deadline)
        for local in _subsets(host, len(host) + 1):
            shapes[local] = tuple((rank,) for rank in local)
    for hosts in _subsets(members, len(members) + 1):
        if len(hosts) > 1:
            shape = _union(hosts)
            shapes[shape] = hosts
            transferable.add(shape)
    return shapes, transferable


def _domain(topology, groups, lanes, work, deadline):
    ranks = topology.ranks
    width = (
        ranks
        + len(topology.links)
        + sum(len(group.links) for group in topology.capacity_groups)
    )
    count = (
        (1 << len(groups))
        - len(groups)
        - 1
        + sum((1 << len(group.members)) - 1 for group in groups)
    )
    if width * count * lanes > exact._MAX_MODEL_TERMS:
        raise HierarchicalSearchError(
            "model-limit", "hierarchical model exceeds its term limit for one round"
        )
    work.charge(count * lanes)
    shapes, transferable = _shapes(groups, deadline)
    keys = tuple(sorted(shapes))
    index = {shape: offset for offset, shape in enumerate(keys)}
    recipes = {}
    terms = width * count
    for shape in keys:
        exact._budget_ms(deadline)
        units = shapes[shape]
        size = len(units)
        if size <= 1:
            continue
        choices = (1 << size) - 2
        memberships = size * ((1 << (size - 1)) - 1)
        terms += ranks * (1 + choices + memberships)
        if terms * lanes > exact._MAX_MODEL_TERMS:
            raise HierarchicalSearchError(
                "model-limit", "hierarchical model exceeds its term limit for one round"
            )
        work.charge(choices + memberships)
        parts = tuple(_subsets(tuple(range(size)), size))
        coverage = [[] for _ in units]
        for part_index, part in enumerate(parts):
            for unit in part:
                coverage[unit].append(part_index)
        recipes[index[shape]] = (
            tuple(index[_union(units[unit] for unit in part)] for part in parts),
            tuple(map(tuple, coverage)),
        )
    payloads = tuple(
        tuple(Slot(rank, lane) for rank in shape)
        for lane in range(lanes)
        for shape in keys
    )
    whole_hosts = frozenset(
        payload
        for offset, payload in enumerate(payloads)
        if keys[offset % count] in transferable
    )
    replicated = {}
    for lane in range(lanes):
        start = lane * count
        for address, (operands, coverage) in recipes.items():
            replicated[start + address] = (
                tuple(start + part for part in operands),
                coverage,
            )
    return payloads, whole_hosts, replicated, terms * lanes


class _HostedEncoding(exact._Encoding):
    def __init__(
        self, topology, goals, payloads, deadline, recipes, whole_hosts, owners, cap
    ):
        self.fabric = tuple(
            index
            for index, link in enumerate(topology.links)
            if owners[link.source] != owners[link.target]
        )
        self.fabric_cap = cap

        def can_send(payload, link):
            return (
                payload in whole_hosts
                or owners[link.source] == owners[link.target] == owners[payload[0].rank]
            )

        super().__init__(
            topology, goals, payloads, deadline, recipes=recipes, can_send=can_send
        )

    def witness(self, rounds, *, max_fabric_transfers=None):
        conditions = self._goals_at(rounds)
        cap = self.fabric_cap if max_fabric_transfers is None else max_fabric_transfers
        if cap is not None:
            self._remaining_ms()
            sends = [
                move
                for step in self.sends[:rounds]
                for edge in self.fabric
                for move, allowed in zip(
                    step[edge], self.allowed_sends[edge], strict=True
                )
                if allowed
            ]
            if len(sends) > cap:
                conditions.append(self.z3.AtMost(*sends, cap))
        return self._query(
            conditions, f"hierarchical {rounds} rounds with fabric cap {cap}"
        )


def _fabric_minimum(encoding, problem, rounds, model, lower):
    topology, request, layout, groups = problem

    def materialize(witness):
        plan = encoding.materialize(topology, request, layout, witness, rounds)
        return plan, validate_hierarchical_reduction(plan, groups)

    plan, handoffs = materialize(model)
    while lower < len(handoffs):
        cap = (lower + len(handoffs)) // 2
        try:
            witness = encoding.witness(rounds, max_fabric_transfers=cap)
        except exact._ExactUnproved as error:
            return HierarchicalReduction(plan, handoffs, lower, error.reason)
        if witness is None:
            lower = cap + 1
        else:
            plan, handoffs = materialize(witness)
            if len(handoffs) > cap:
                raise RuntimeError("hierarchical fabric witness exceeds its proven cap")
    if len(handoffs) != lower:
        raise RuntimeError("hierarchical fabric witness contradicts the lower bound")
    return HierarchicalReduction(plan, handoffs, lower)


def _synthesize(topology, request, groups, owners, maximum, cap, deadline, work):
    lanes = request.input_count(topology.ranks, 0)
    # Each lane connects all hosts. AllReduce also has an incoming dependency
    # on every host, since every host needs a result containing remote inputs.
    per_lane = (
        len(groups) if request.collective is Collective.ALLREDUCE else len(groups) - 1
    )
    fabric_floor = per_lane * lanes
    if cap is not None and cap < fabric_floor:
        raise HierarchicalSearchError(
            "infeasible", f"at least {fabric_floor} fabric transfers are required"
        )
    work.charge(topology.ranks * lanes + len(topology.links))
    layout = exact._output_origins(topology, request)
    goals = exact._remote_goals(layout)
    path, _, cut = exact._bounds_for_search(topology, goals, layout, deadline)
    lower = max(path, cut.rounds if cut is not None else 0)
    if lower > maximum:
        raise HierarchicalSearchError(
            "infeasible", f"paths and capacities require at least {lower} rounds"
        )
    payloads, whole_hosts, recipes, terms = _domain(
        topology, groups, lanes, work, deadline
    )
    requested = min(maximum, exact._publication_limit(topology, payloads))
    encoded_terms = min(work.remaining, exact._MAX_MODEL_TERMS)
    limit = min(requested, encoded_terms // terms)
    outcome = None
    if lower <= limit:
        encoding = _HostedEncoding(
            topology, goals, payloads, deadline, recipes, whole_hosts, owners, cap
        )
        outcome = exact._search(encoding, lower, limit)
    if outcome is None:
        if limit < requested:
            reason = (
                "work-limit"
                if work.remaining < exact._MAX_MODEL_TERMS
                else "model-limit"
            )
            raise HierarchicalSearchError(
                reason,
                f"hierarchical model budget prevents searching past {limit} rounds",
            )
        raise HierarchicalSearchError(
            "infeasible",
            f"no hierarchical schedule satisfies the bounds within {limit} rounds",
        )
    rounds, model = outcome
    return _fabric_minimum(
        encoding, (topology, request, layout, groups), rounds, model, fabric_floor
    )


def compile_exact_hierarchical_reduction(
    topology: Topology,
    request: Request,
    groups: Iterable[RankGroup],
    *,
    max_rounds: int,
    timeout_ms: int = exact.DEFAULT_EXACT_TIMEOUT_MS,
    max_fabric_transfers: int | None = None,
    max_work_items: int = DEFAULT_HIERARCHICAL_WORK_ITEMS,
) -> HierarchicalReduction:
    """Minimize synchronous rounds and then fabric transfers in the host model.

    Any rank can serve as a reducer or gateway. Local contributions become a
    complete host sum before crossing the fabric or combining with other hosts.
    """
    _integer(max_rounds, "max_rounds", 0)
    if max_fabric_transfers is not None:
        _integer(max_fabric_transfers, "max_fabric_transfers", 0)
    deadline = exact._exact_deadline(timeout_ms)
    work = _Work(max_work_items)
    groups, owners = _problem(topology, request, groups)
    try:
        return _synthesize(
            topology,
            request,
            groups,
            owners,
            max_rounds,
            max_fabric_transfers,
            deadline,
            work,
        )
    except exact._UnreachableOutput as error:
        raise HierarchicalSearchError("unreachable", str(error)) from error
    except exact._ExactUnproved as error:
        raise HierarchicalSearchError(error.reason, str(error)) from error
    except _WorkLimit as error:
        raise HierarchicalSearchError(
            "work-limit", "hierarchical planning exceeds its work budget"
        ) from error
