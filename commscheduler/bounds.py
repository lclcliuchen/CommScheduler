# Licensed under the MIT License.

"""Checkable dependency and communication bounds for a collective request."""

from collections import deque
from dataclasses import dataclass
from itertools import combinations
from time import monotonic_ns

from .model import Collective, CustomRequest, Request, Slot, Topology, _integer
from .provenance import output_count, output_rows

DEFAULT_BOUND_WORK_ITEMS = 250_000


@dataclass(frozen=True, slots=True)
class PathBound:
    """A unit-hop potential from an input slot to a requested output offset."""

    origin: Slot
    output: Slot
    potentials: tuple[int, ...]
    reduction_rounds: int

    @property
    def hops(self) -> int:
        return self.potentials[self.output.rank]

    @property
    def rounds(self) -> int:
        return self.hops + self.reduction_rounds


@dataclass(frozen=True, slots=True)
class CutBound:
    """Independent output projections and a cover of their crossing links."""

    side: tuple[int, ...]
    outbound_outputs: tuple[Slot, ...]
    inbound_outputs: tuple[Slot, ...]
    links: tuple[tuple[int, int], ...]
    groups: tuple[str, ...]
    capacity: int
    transfer_cost: int

    @property
    def transfers(self) -> int:
        return len(self.outbound_outputs) + len(self.inbound_outputs)

    @property
    def rounds(self) -> int | None:
        return (
            (self.transfers + self.capacity - 1) // self.capacity
            if self.capacity
            else None
        )


@dataclass(frozen=True, slots=True)
class CollectiveBounds:
    """Verified lower bounds, including partial results under a work limit."""

    status: str
    path: PathBound | None = None
    congestion: CutBound | None = None
    cost: CutBound | None = None
    cuts_examined: int = 0

    @property
    def rounds(self) -> int | None:
        if self.status == "unreachable":
            return None
        return max(
            self.path.rounds if self.path else 0,
            self.congestion.rounds if self.congestion else 0,
        )

    @property
    def network_steps(self) -> int | None:
        if self.status == "unreachable":
            return None
        return self.path.hops if self.path else 0

    @property
    def transfer_cost(self) -> int | None:
        if self.status == "unreachable":
            return None
        return self.cost.transfer_cost if self.cost else 0


class _WorkLimit(RuntimeError):
    pass


class _Work:
    def __init__(self, limit, *, deadline=None):
        _integer(limit, "bounds work item budget", 1)
        self.remaining = limit
        self.deadline = deadline

    def charge(self, amount):
        self.remaining -= amount
        if self.remaining < 0 or (
            self.deadline is not None and monotonic_ns() >= self.deadline
        ):
            raise _WorkLimit


def _check_request(topology, request):
    if not isinstance(topology, Topology) or not isinstance(
        request, (Request, CustomRequest)
    ):
        raise TypeError("collective bounds require a Topology and a collective request")
    request.check_ranks(topology.ranks)


def _request_layout(topology, request, work):
    ranks = topology.ranks
    work.charge(ranks + len(topology.links))
    count = output_count(request, ranks)
    work.charge(count)
    if isinstance(request, CustomRequest):
        for row in request.output_sources:
            work.charge(sum(map(len, row)))
    else:
        combining = request.collective in (
            Collective.ALLREDUCE,
            Collective.REDUCE_SCATTER,
        )
        work.charge(count * (ranks if combining else 1))
    return output_rows(topology, request)


def _distances(root, outgoing):
    distances = {root: 0}
    queue = deque((root,))
    while queue:
        rank = queue.popleft()
        for peer in outgoing[rank]:
            if peer not in distances:
                distances[peer] = distances[rank] + 1
                queue.append(peer)
    return distances


def _dependencies(topology, rows, work):
    ranks = topology.ranks
    outgoing = [[] for _ in range(ranks)]
    for link in topology.links:
        outgoing[link.source].append(link.target)
    cached = {}
    strongest = (0, 0)
    for target, row in enumerate(rows):
        for index, payload in enumerate(row):
            work.charge(len(payload))
            reduction = int(len(payload) > 1)
            for origin in payload:
                if origin.rank == target:
                    distances = {target: 0}
                else:
                    if origin.rank not in cached:
                        work.charge(ranks + len(topology.links))
                        cached[origin.rank] = _distances(origin.rank, outgoing)
                    distances = cached[origin.rank]
                if target not in distances:
                    yield CutBound(
                        tuple(sorted(distances)),
                        (Slot(target, index),),
                        (),
                        (),
                        (),
                        0,
                        0,
                    )
                    return
                hops = distances[target]
                if (hops, reduction) > strongest:
                    work.charge(ranks)
                    potentials = tuple(
                        min(hops, distances.get(rank, hops)) for rank in range(ranks)
                    )
                    yield PathBound(origin, Slot(target, index), potentials, reduction)
                    strongest = hops, reduction


def _insert(vector, basis, work):
    # Each outside value is a linear combination of cut messages after
    # projection onto the inputs on the other side, including over GF(2).
    while vector:
        work.charge(len(vector))
        pivot = max(vector)
        previous = basis.get(pivot)
        if previous is None:
            basis[pivot] = vector
            return True
        work.charge(len(previous))
        vector ^= previous
    return False


def _projection(payload, side, origins_inside):
    return {origin for origin in payload if (origin.rank in side) == origins_inside}


def _outputs_across(rows, side, work):
    basis = ({}, {})
    witnesses = ([], [])
    for rank, row in enumerate(rows):
        direction = int(rank in side)
        for index, payload in enumerate(row):
            work.charge(len(payload))
            if _insert(
                _projection(payload, side, not direction), basis[direction], work
            ):
                witnesses[direction].append(Slot(rank, index))
    return tuple(witnesses[0]), tuple(witnesses[1])


def _crossing_links(topology, side):
    outbound = {}
    inbound = {}
    for link in topology.links:
        starts = link.source in side
        if starts != (link.target in side):
            (outbound if starts else inbound)[(link.source, link.target)] = link
    return outbound, inbound


def _capacity_cover(topology, crossing, work):
    work.charge(len(crossing))
    remaining = set(crossing)
    choices = []
    for group in topology.capacity_groups:
        work.charge(len(group.links))
        covered = remaining.intersection(group.links)
        saving = sum(crossing[edge].capacity for edge in covered) - group.capacity
        if saving > 0:
            choices.append((-saving, group, covered))
    groups = []
    capacity = 0
    for _, group, covered in sorted(choices):
        work.charge(len(covered))
        useful = remaining & covered
        if sum(crossing[edge].capacity for edge in useful) > group.capacity:
            groups.append(group.name)
            capacity += group.capacity
            remaining.difference_update(useful)
    return (
        tuple(sorted(remaining)),
        tuple(sorted(groups)),
        capacity + sum(crossing[edge].capacity for edge in remaining),
    )


def _direction_cost(outbound, inbound, forward, backward):
    return len(forward) * min(
        (link.cost for link in outbound.values()), default=0
    ) + len(backward) * min((link.cost for link in inbound.values()), default=0)


def _cut_witnesses(topology, rows, boundary, work):
    work.charge(topology.ranks + len(topology.links))
    side = frozenset(boundary)
    forward, backward = _outputs_across(rows, side, work)
    outbound, inbound = _crossing_links(topology, side)
    variants = [(forward, (), outbound), ((), backward, inbound)]
    if forward and backward:
        work.charge(len(outbound) + len(inbound))
        variants.append((forward, backward, outbound | inbound))
    for left, right, edges in variants:
        if left or right:
            links, groups, capacity = _capacity_cover(topology, edges, work)
            work.charge(len(outbound) + len(inbound))
            cost = _direction_cost(outbound, inbound, left, right)
            yield CutBound(boundary, left, right, links, groups, capacity, cost)


def _best_cuts(topology, rows, work):
    congestion = cost = None
    examined = 0
    ranks = topology.ranks
    try:
        for size in range(1, ranks // 2 + 1):
            for boundary in combinations(range(ranks), size):
                if size * 2 == ranks and boundary[0] != 0:
                    break
                for cut in _cut_witnesses(topology, rows, boundary, work):
                    if cut.capacity == 0:
                        return cut, cost, examined + 1, "unreachable"
                    if congestion is None or cut.rounds > congestion.rounds:
                        congestion = cut
                    if cost is None or cut.transfer_cost > cost.transfer_cost:
                        cost = cut
                examined += 1
    except _WorkLimit:
        return congestion, cost, examined, "incomplete"
    return congestion, cost, examined, "complete"


def certify_bounds(
    topology: Topology,
    request: Request | CustomRequest,
    *,
    max_work_items: int = DEFAULT_BOUND_WORK_ITEMS,
) -> CollectiveBounds:
    """Certify a round lower bound and an aggregate link-cost lower bound."""
    _check_request(topology, request)
    work = _Work(max_work_items)
    path = None
    try:
        rows = _request_layout(topology, request, work)
        for proof in _dependencies(topology, rows, work):
            if isinstance(proof, CutBound):
                return CollectiveBounds("unreachable", path, proof)
            path = proof
    except _WorkLimit:
        return CollectiveBounds("incomplete", path)
    if path is None or path.hops == 0:
        return CollectiveBounds("complete", path)
    congestion, cost, examined, status = _best_cuts(topology, rows, work)
    return CollectiveBounds(status, path, congestion, cost, examined)


def _payload_at(rows, output):
    if not isinstance(output, Slot):
        raise TypeError("bound outputs must be Slot records for logical output offsets")
    if output.rank >= len(rows) or output.index >= len(rows[output.rank]):
        raise ValueError("bound refers to a missing logical output")
    return rows[output.rank][output.index]


def _verify_path(topology, rows, proof, work):
    if not isinstance(proof, PathBound):
        raise TypeError("expected a PathBound certificate")
    payload = _payload_at(rows, proof.output)
    if proof.origin not in payload:
        raise ValueError("path certificate input does not contribute to its output")
    work.charge(topology.ranks + len(topology.links))
    if len(proof.potentials) != topology.ranks:
        raise ValueError("path certificate needs one potential per rank")
    for potential in proof.potentials:
        _integer(potential, "path potential", 0)
    if proof.potentials[proof.origin.rank] != 0 or any(
        proof.potentials[link.target] > proof.potentials[link.source] + 1
        for link in topology.links
    ):
        raise ValueError("path potentials violate a directed hop constraint")
    _integer(proof.reduction_rounds, "path reduction rounds", 0)
    if proof.reduction_rounds != (len(payload) > 1):
        raise ValueError("path certificate misstates the local reduction requirement")


def _verify_cut(topology, rows, proof, work):
    if not isinstance(proof, CutBound):
        raise TypeError("expected a CutBound certificate")
    work.charge(len(proof.side) + len(topology.links) + topology.ranks)
    for rank in proof.side:
        _integer(rank, "cut rank", 0)
    side = frozenset(proof.side)
    if (
        not side
        or len(side) != len(proof.side)
        or len(side) >= topology.ranks
        or max(side) >= topology.ranks
    ):
        raise ValueError("cut certificate needs a proper set of distinct ranks")
    if proof.transfers == 0:
        raise ValueError("cut certificate requires an output across its boundary")
    for outputs, origins_inside in (
        (proof.outbound_outputs, True),
        (proof.inbound_outputs, False),
    ):
        basis = {}
        for output in outputs:
            payload = _payload_at(rows, output)
            work.charge(len(payload))
            if (output.rank in side) == origins_inside:
                raise ValueError("certified output is on the wrong side of the cut")
            if not _insert(_projection(payload, side, origins_inside), basis, work):
                raise ValueError("cut certificate outputs are not linearly independent")

    outbound, inbound = _crossing_links(topology, side)
    crossing = (outbound if proof.outbound_outputs else {}) | (
        inbound if proof.inbound_outputs else {}
    )
    work.charge(len(proof.links) + len(proof.groups) + len(topology.capacity_groups))
    links = set(proof.links)
    groups = set(proof.groups)
    named = {group.name: group for group in topology.capacity_groups}
    if (
        len(links) != len(proof.links)
        or len(groups) != len(proof.groups)
        or links - crossing.keys()
        or groups - named.keys()
    ):
        raise ValueError(
            "cut certificate names duplicate or unknown capacity constraints"
        )
    covered = links.copy()
    capacity = sum(crossing[edge].capacity for edge in links)
    for name in groups:
        group = named[name]
        work.charge(len(group.links))
        covered.update(group.links)
        capacity += group.capacity
    _integer(proof.capacity, "cut capacity", 0)
    if crossing.keys() - covered or proof.capacity != capacity:
        raise ValueError("cut certificate capacity cover is invalid")
    _integer(proof.transfer_cost, "cut transfer cost", 0)
    work.charge(len(outbound) + len(inbound))
    if proof.transfer_cost != _direction_cost(
        outbound, inbound, proof.outbound_outputs, proof.inbound_outputs
    ):
        raise ValueError("cut certificate transfer cost is invalid")


def validate_bounds(
    topology: Topology,
    request: Request | CustomRequest,
    result: CollectiveBounds,
    *,
    max_work_items: int = DEFAULT_BOUND_WORK_ITEMS,
) -> None:
    """Verify the reported inequalities without repeating the cut search."""
    _check_request(topology, request)
    if not isinstance(result, CollectiveBounds):
        raise TypeError("expected a CollectiveBounds result")
    if result.status not in ("complete", "incomplete", "unreachable"):
        raise ValueError("unknown collective bounds status")
    _integer(result.cuts_examined, "examined cuts", 0)
    if any(
        proof is not None and not isinstance(proof, CutBound)
        for proof in (result.congestion, result.cost)
    ):
        raise TypeError(
            "expected CutBound certificates for congestion and transfer cost"
        )
    zero_cut = result.congestion is not None and result.congestion.capacity == 0
    if (result.status == "unreachable") != zero_cut or (
        result.cost is not None and result.cost.capacity == 0
    ):
        raise ValueError("unreachable bounds require a zero-capacity cut certificate")
    work = _Work(max_work_items)
    try:
        if result.path is None and result.congestion is None and result.cost is None:
            return
        rows = _request_layout(topology, request, work)
        if result.path is not None:
            _verify_path(topology, rows, result.path, work)
        if result.congestion is not None:
            _verify_cut(topology, rows, result.congestion, work)
        if result.cost is not None and result.cost != result.congestion:
            _verify_cut(topology, rows, result.cost, work)
    except _WorkLimit:
        raise ValueError(
            "certificate verification exhausted its work item budget"
        ) from None
