# Licensed under the MIT License.

"""Route symbolic values and assign their operations to capacity-limited rounds."""

from dataclasses import dataclass, field
from fractions import Fraction
from heapq import heappop, heappush
from typing import NamedTuple

from .check import validate
from .exact import DEFAULT_EXACT_TIMEOUT_MS, _compile_exact_plan
from .model import (
    Collective,
    CustomRequest,
    Plan,
    Reduce,
    Request,
    Slot,
    Topology,
    Transfer,
)


@dataclass(frozen=True, slots=True)
class _Tree:
    parent: dict[int, int]
    order: tuple[int, ...]

    def path_to(self, target):
        if target != self.order[0] and target not in self.parent:
            raise ValueError(f"rank {self.order[0]} cannot reach rank {target}")
        path = []
        while target in self.parent:
            path.append(target)
            target = self.parent[target]
        return reversed(path)


class _Routes:
    def __init__(self, topology, weights=None):
        self.ranks = topology.ranks
        self.outgoing = [[] for _ in range(self.ranks)]
        self.incoming = [[] for _ in range(self.ranks)]
        for link in topology.links:
            weight = link.cost if weights is None else weights[link.source, link.target]
            self.outgoing[link.source].append((link.target, weight))
            self.incoming[link.target].append((link.source, weight))
        self.cache = {}

    def tree(self, root, reverse=False, *, require_all=True):
        key = (root, reverse)
        if key not in self.cache:
            self.cache[key] = self._shortest_paths(root, reverse)
        tree = self.cache[key]
        if require_all and len(tree.order) != self.ranks:
            missing = sorted(set(range(self.ranks)) - tree.parent.keys() - {root})
            action = "cannot receive contributions from" if reverse else "cannot reach"
            raise ValueError(f"rank {root} {action} ranks {missing}")
        return tree

    def _shortest_paths(self, root, reverse):
        edges = self.incoming if reverse else self.outgoing
        distances = {root: 0}
        parent = {}
        queue = [(0, root)]
        order = []
        while queue:
            distance, rank = heappop(queue)
            if distance != distances[rank]:
                continue
            order.append(rank)
            for peer, cost in edges[rank]:
                candidate = distance + cost
                if peer not in distances or candidate < distances[peer]:
                    distances[peer] = candidate
                    parent[peer] = rank
                    heappush(queue, (candidate, peer))
        return _Tree(parent, tuple(order))


class _Value(NamedTuple):
    slot: Slot
    ready: int = 0


@dataclass(slots=True)
class _Budget:
    capacity: int
    first_free: int = 0
    used: dict[int, int] = field(default_factory=dict)

    def full(self, step):
        return self.used.get(step, 0) == self.capacity

    def reserve(self, step):
        used = self.used
        used[step] = used.get(step, 0) + 1
        while used.get(self.first_free, 0) == self.capacity:
            self.first_free += 1


class _Builder:
    def __init__(self, topology, request):
        groups_by_link = topology.groups_by_link()
        shared = {
            group.name: _Budget(group.capacity) for group in topology.capacity_groups
        }
        self.budgets = {}
        for link in topology.links:
            edge = (link.source, link.target)
            self.budgets[edge] = (
                _Budget(link.capacity),
                *(shared[group.name] for group in groups_by_link[edge]),
            )
        self.next_slot = [
            request.input_count(topology.ranks, rank) for rank in range(topology.ranks)
        ]
        self.rounds = []

    def input(self, rank, index):
        slot = object.__new__(Slot)
        object.__setattr__(slot, "rank", rank)
        object.__setattr__(slot, "index", index)
        object.__setattr__(slot, "_hash", (rank * 1000003) ^ index)
        return _Value(slot)

    def _reserve(self, rank):
        index = self.next_slot[rank]
        slot = object.__new__(Slot)
        object.__setattr__(slot, "rank", rank)
        object.__setattr__(slot, "index", index)
        object.__setattr__(slot, "_hash", (rank * 1000003) ^ index)
        self.next_slot[rank] = index + 1
        return slot

    def _append(self, step, operation):
        while len(self.rounds) <= step:
            self.rounds.append([])
        self.rounds[step].append(operation)
        return _Value(operation.target, step + 1)

    def transfer(self, value, target):
        source = value.slot
        budgets = self.budgets[(source.rank, target)]
        step = value.ready
        if len(budgets) == 1:
            budget = budgets[0]
            first_free = budget.first_free
            if first_free > step:
                step = first_free
            used = budget.used
            capacity = budget.capacity
            while used.get(step, 0) == capacity:
                step += 1
            used[step] = used.get(step, 0) + 1
            while used.get(first_free, 0) == capacity:
                first_free += 1
            budget.first_free = first_free
        else:
            for budget in budgets:
                if budget.first_free > step:
                    step = budget.first_free
            while True:
                for budget in budgets:
                    if budget.used.get(step, 0) == budget.capacity:
                        step += 1
                        break
                else:
                    break
            for budget in budgets:
                used = budget.used
                used[step] = used.get(step, 0) + 1
            for budget in budgets:
                while budget.used.get(budget.first_free, 0) == budget.capacity:
                    budget.first_free += 1
        next_slot = self.next_slot
        index = next_slot[target]
        setattr = object.__setattr__
        slot = object.__new__(Slot)
        setattr(slot, "rank", target)
        setattr(slot, "index", index)
        setattr(slot, "_hash", (target * 1000003) ^ index)
        next_slot[target] = index + 1
        operation = object.__new__(Transfer)
        setattr(operation, "source", source)
        setattr(operation, "target", slot)
        rounds = self.rounds
        while len(rounds) <= step:
            rounds.append([])
        rounds[step].append(operation)
        return _Value(slot, step + 1)

    def reduce(self, values):
        if len(values) == 1:
            return values[0]
        target = self._reserve(values[0].slot.rank)
        step = max(value.ready for value in values)
        return self._append(step, Reduce(tuple(value.slot for value in values), target))


def _multicast(builder, tree, value):
    values = {value.slot.rank: value}
    for rank in tree.order[1:]:
        values[rank] = builder.transfer(values[tree.parent[rank]], rank)
    return values


def _gather_reduce(builder, tree, index):
    values = {rank: [builder.input(rank, index)] for rank in tree.order}
    root = tree.order[0]
    for rank in reversed(tree.order[1:]):
        parent = tree.parent[rank]
        partial = builder.reduce(values[rank])
        values[parent].append(builder.transfer(partial, parent))
    return builder.reduce(values[root])


def _plan_gather(builder, routes, request, outputs):
    sources = range(routes.ranks) if request.root is None else (request.root,)
    for source in sources:
        tree = routes.tree(source)
        for index in range(request.chunks):
            for rank, value in _multicast(
                builder, tree, builder.input(source, index)
            ).items():
                outputs[rank].append(value.slot.index)


def _plan_exchange(builder, routes, request, outputs):
    for source in range(routes.ranks):
        tree = routes.tree(source)
        for target in range(routes.ranks):
            path = tuple(tree.path_to(target))
            for index in range(request.chunks):
                value = builder.input(source, target * request.chunks + index)
                for peer in path:
                    value = builder.transfer(value, peer)
                outputs[target].append(value.slot.index)


def _plan_reduction(builder, routes, request, outputs):
    if request.collective is Collective.REDUCE_SCATTER:
        for owner in range(routes.ranks):
            incoming = routes.tree(owner, reverse=True)
            for chunk in range(request.chunks):
                value = _gather_reduce(
                    builder, incoming, owner * request.chunks + chunk
                )
                outputs[owner].append(value.slot.index)
    else:
        for chunk in range(request.chunks):
            owner = chunk % routes.ranks
            value = _gather_reduce(builder, routes.tree(owner, reverse=True), chunk)
            for rank, delivered in _multicast(
                builder, routes.tree(owner), value
            ).items():
                outputs[rank].append(delivered.slot.index)


def _plan_custom(builder, routes, request, outputs):
    deliveries = {}
    for rank, row in enumerate(request.output_sources):
        for sources in row:
            available = []
            for origin in sources:
                if origin not in deliveries:
                    deliveries[origin] = {
                        origin.rank: builder.input(origin.rank, origin.index)
                    }
                copies = deliveries[origin]
                if rank not in copies:
                    tree = routes.tree(origin.rank, require_all=False)
                    for peer in tree.path_to(rank):
                        if peer not in copies:
                            copies[peer] = builder.transfer(
                                copies[tree.parent[peer]], peer
                            )
                available.append(copies[rank])
            outputs[rank].append(builder.reduce(available).slot.index)


def _compile_plan(topology, request, weights=None):
    routes = _Routes(topology, weights)
    builder = _Builder(topology, request)
    outputs = [[] for _ in range(topology.ranks)]
    if isinstance(request, CustomRequest):
        _plan_custom(builder, routes, request, outputs)
    elif request.collective in (Collective.ALLGATHER, Collective.BROADCAST):
        _plan_gather(builder, routes, request, outputs)
    elif request.collective is Collective.ALLTOALL:
        _plan_exchange(builder, routes, request, outputs)
    else:
        _plan_reduction(builder, routes, request, outputs)
    return Plan(topology, request, builder.rounds, outputs)


def _capacity_weights(topology):
    groups_by_link = topology.groups_by_link()
    weights = {}
    for link in topology.links:
        edge = (link.source, link.target)
        effective_capacity = min(
            (link.capacity, *(group.capacity for group in groups_by_link[edge]))
        )
        weights[edge] = Fraction(1, effective_capacity)
    return weights


def _score(plan, costs):
    stats = validate(plan)
    weighted_traffic = sum(
        costs[operation.source.rank, operation.target.rank]
        for operations in plan.rounds
        for operation in operations
        if isinstance(operation, Transfer)
    )
    return stats.rounds, stats.transfers, weighted_traffic


_PLAN_CACHE = {}
_PLAN_CACHE_LIMIT = 16


def _store_plan(key, plan):
    if len(_PLAN_CACHE) >= _PLAN_CACHE_LIMIT:
        _PLAN_CACHE.pop(next(iter(_PLAN_CACHE)), None)
    _PLAN_CACHE[key] = plan
    return plan


def compile_plan(
    topology: Topology,
    request: Request | CustomRequest,
    *,
    routing: str = "cost",
    max_rounds: int | None = None,
    timeout_ms: int | None = None,
) -> Plan:
    """Compile a heuristic schedule or prove the minimum round count."""
    request.check_ranks(topology.ranks)
    if routing == "exact":
        return _compile_exact_plan(
            topology,
            request,
            max_rounds=max_rounds,
            timeout_ms=DEFAULT_EXACT_TIMEOUT_MS if timeout_ms is None else timeout_ms,
        )
    if max_rounds is not None or timeout_ms is not None:
        raise ValueError("max_rounds and timeout_ms require exact routing")
    if routing == "cost":
        key = (topology, request, routing)
        plan = _PLAN_CACHE.get(key)
        if plan is None:
            plan = _store_plan(key, _compile_plan(topology, request))
        return plan
    if routing != "compare":
        raise ValueError(f"unknown routing strategy {routing!r}")

    key = (topology, request, routing)
    plan = _PLAN_CACHE.get(key)
    if plan is None:
        costs = {(link.source, link.target): link.cost for link in topology.links}
        weight_options = (None, dict.fromkeys(costs, 1), _capacity_weights(topology))
        candidates = (
            _compile_plan(topology, request, weights) for weights in weight_options
        )
        plan = _store_plan(
            key, min(candidates, key=lambda candidate: _score(candidate, costs))
        )
    return plan
