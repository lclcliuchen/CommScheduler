# Licensed under the MIT License.

"""Route symbolic values and assign their operations to capacity-limited rounds."""

from dataclasses import dataclass
from heapq import heappop, heappush

from .model import Collective, Plan, Reduce, Request, Slot, Topology, Transfer


@dataclass(frozen=True, slots=True)
class _Tree:
    parent: dict[int, int]
    order: tuple[int, ...]

    def path_to(self, target):
        path = []
        while target in self.parent:
            path.append(target)
            target = self.parent[target]
        return reversed(path)


class _Routes:
    def __init__(self, topology):
        self.ranks = topology.ranks
        self.outgoing = [[] for _ in range(self.ranks)]
        self.incoming = [[] for _ in range(self.ranks)]
        for link in topology.links:
            self.outgoing[link.source].append((link.target, link.cost))
            self.incoming[link.target].append((link.source, link.cost))
        self.cache = {}

    def tree(self, root, reverse=False):
        key = (root, reverse)
        if key in self.cache:
            return self.cache[key]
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
        if len(order) != self.ranks:
            missing = sorted(set(range(self.ranks)) - distances.keys())
            action = "cannot receive contributions from" if reverse else "cannot reach"
            raise ValueError(f"rank {root} {action} ranks {missing}")
        result = _Tree(parent, tuple(order))
        self.cache[key] = result
        return result


@dataclass(frozen=True, slots=True)
class _Value:
    slot: Slot
    ready: int = 0


class _Builder:
    def __init__(self, topology, request):
        self.capacity = {(link.source, link.target): link.capacity for link in topology.links}
        self.first_free = dict.fromkeys(self.capacity, 0)
        self.link_use = {edge: {} for edge in self.capacity}
        self.next_slot = [request.input_count(topology.ranks, rank) for rank in range(topology.ranks)]
        self.rounds = []

    def input(self, rank, index):
        return _Value(Slot(rank, index))

    def _reserve(self, rank):
        slot = Slot(rank, self.next_slot[rank])
        self.next_slot[rank] += 1
        return slot

    def _append(self, step, operation):
        while len(self.rounds) <= step:
            self.rounds.append([])
        self.rounds[step].append(operation)
        return _Value(operation.target, step + 1)

    def transfer(self, value, target):
        edge = (value.slot.rank, target)
        usage = self.link_use[edge]
        capacity = self.capacity[edge]
        step = max(value.ready, self.first_free[edge])
        while usage.get(step, 0) == capacity:
            step += 1
        usage[step] = usage.get(step, 0) + 1
        if step == self.first_free[edge]:
            while usage.get(self.first_free[edge], 0) == capacity:
                self.first_free[edge] += 1
        return self._append(step, Transfer(value.slot, self._reserve(target)))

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
            for rank, value in _multicast(builder, tree, builder.input(source, index)).items():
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
                value = _gather_reduce(builder, incoming, owner * request.chunks + chunk)
                outputs[owner].append(value.slot.index)
    else:
        for chunk in range(request.chunks):
            owner = chunk % routes.ranks
            value = _gather_reduce(builder, routes.tree(owner, reverse=True), chunk)
            for rank, delivered in _multicast(builder, routes.tree(owner), value).items():
                outputs[rank].append(delivered.slot.index)


def compile_plan(topology: Topology, request: Request) -> Plan:
    """Build a deterministic, topology-constrained plan for the requested collective."""
    request.check_ranks(topology.ranks)
    routes = _Routes(topology)
    builder = _Builder(topology, request)
    outputs = [[] for _ in range(topology.ranks)]
    if request.collective in (Collective.ALLGATHER, Collective.BROADCAST):
        _plan_gather(builder, routes, request, outputs)
    elif request.collective is Collective.ALLTOALL:
        _plan_exchange(builder, routes, request, outputs)
    else:
        _plan_reduction(builder, routes, request, outputs)
    return Plan(topology, request, builder.rounds, outputs)
