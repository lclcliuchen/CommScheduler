# Licensed under the MIT License.

"""Match weighted directed topologies and transplant verified plans."""

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from .check import validate
from .model import (
    CapacityGroup,
    Collective,
    CustomRequest,
    Link,
    Plan,
    Reduce,
    Request,
    Slot,
    Topology,
    Transfer,
    _integer,
)

DEFAULT_ISOMORPHISM_STATES = 50_000
_REFINEMENT_PASSES = 8


@dataclass(frozen=True, slots=True)
class TopologyMatch:
    """A rank bijection, a proven mismatch, or a bounded incomplete search."""

    status: Literal["matched", "different", "incomplete"]
    mapping: tuple[int, ...] | None
    states_examined: int


def _rank_mapping(mapping: Iterable[int], ranks: int) -> tuple[int, ...]:
    mapping = tuple(mapping)
    if (
        len(mapping) != ranks
        or any(type(rank) is not int for rank in mapping)
        or set(mapping) != set(range(ranks))
    ):
        raise ValueError("rank mapping must be a permutation of the topology ranks")
    return mapping


def _inverse_rank_mapping(mapping):
    inverse = [0] * len(mapping)
    for source, target in enumerate(mapping):
        inverse[target] = source
    return tuple(inverse)


def relabel_topology(topology: Topology, mapping: Iterable[int]) -> Topology:
    """Relabel every directed edge and shared group using mapping[old_rank]."""
    if not isinstance(topology, Topology):
        raise ValueError("rank relabeling requires a Topology")
    mapping = _rank_mapping(mapping, topology.ranks)
    return Topology(
        topology.ranks,
        tuple(
            Link(mapping[link.source], mapping[link.target], link.capacity, link.cost)
            for link in topology.links
        ),
        tuple(
            CapacityGroup(
                group.name,
                group.capacity,
                tuple(
                    (mapping[source], mapping[target]) for source, target in group.links
                ),
            )
            for group in topology.capacity_groups
        ),
    )


def _group_signatures(groups, mapping):
    # Group labels are names for reporting. Preserve the complete multiset
    # even when separately named groups constrain the same set of links.
    return Counter(
        (
            group.capacity,
            len(group.links),
            tuple(
                sorted(
                    (mapping[source], mapping[target])
                    for source, target in group.links
                    if source in mapping and target in mapping
                )
            ),
        )
        for group in groups
    )


def _group_projections_match(source, target, mapping):
    identity = {rank: rank for rank in mapping.values()}
    return _group_signatures(source.capacity_groups, mapping) == _group_signatures(
        target.capacity_groups, identity
    )


def _edge_signatures(topology):
    memberships = topology.groups_by_link()
    signatures = {}
    for link in topology.links:
        edge = link.source, link.target
        tags = tuple(
            sorted((group.capacity, len(group.links)) for group in memberships[edge])
        )
        signatures[edge] = link.capacity, link.cost, tags
    return signatures


def _adjacency(edges, ranks):
    incoming, outgoing = [[] for _ in range(ranks)], [[] for _ in range(ranks)]
    for (source, target), signature in edges.items():
        outgoing[source].append((target, signature))
        incoming[target].append((source, signature))
    return incoming, outgoing


def _refined_signatures(adjacency, colors):
    incoming, outgoing = adjacency
    return [
        (
            color,
            tuple(sorted((colors[peer], edge) for peer, edge in incoming[rank])),
            tuple(sorted((colors[peer], edge) for peer, edge in outgoing[rank])),
        )
        for rank, color in enumerate(colors)
    ]


def _refine(left, right, ranks):
    left_adj, right_adj = _adjacency(left, ranks), _adjacency(right, ranks)
    left_colors = right_colors = [0] * ranks
    color_count = 1
    for _ in range(_REFINEMENT_PASSES):
        signatures = _refined_signatures(left_adj, left_colors) + _refined_signatures(
            right_adj, right_colors
        )
        index = {
            signature: color
            for color, signature in enumerate(dict.fromkeys(signatures))
        }
        left_colors = [index[signature] for signature in signatures[:ranks]]
        right_colors = [index[signature] for signature in signatures[ranks:]]
        if Counter(left_colors) != Counter(right_colors):
            return None
        if len(index) == color_count:
            break
        color_count = len(index)
    return left_colors, right_colors


def _compatible_edges(left, right, source, target, assigned):
    for known_source, known_target in assigned.items():
        if left.get((source, known_source)) != right.get((target, known_target)):
            return False
        if left.get((known_source, source)) != right.get((known_target, target)):
            return False
    return True


def find_topology_isomorphism(
    source: Topology,
    target: Topology,
    *,
    max_states: int = DEFAULT_ISOMORPHISM_STATES,
) -> TopologyMatch:
    """Search for a deterministic rank bijection preserving all constraints.

    Link direction, cost, and capacity must match. A capacity group matches
    by its limit and directed membership, with its label free to change.
    The state budget counts attempted partial rank assignments and exhaustion
    returns an incomplete result.
    """
    _integer(max_states, "isomorphism state budget", 1)
    if not isinstance(source, Topology) or not isinstance(target, Topology):
        raise ValueError("topology matching requires two Topology records")
    if source.ranks != target.ranks:
        return TopologyMatch("different", None, 0)
    if source == target:
        return TopologyMatch("matched", tuple(range(source.ranks)), 0)

    ranks = source.ranks
    left, right = _edge_signatures(source), _edge_signatures(target)
    if Counter(left.values()) != Counter(
        right.values()
    ) or not _group_projections_match(source, target, {}):
        return TopologyMatch("different", None, 0)
    colors = _refine(left, right, ranks)
    if colors is None:
        return TopologyMatch("different", None, 0)
    left_colors, right_colors = colors
    candidates = defaultdict(list)
    for rank, color in enumerate(right_colors):
        candidates[color].append(rank)
    order = sorted(
        range(ranks), key=lambda rank: (len(candidates[left_colors[rank]]), rank)
    )

    assigned = {}
    used = set()
    states = 0
    stack = [iter(candidates[left_colors[order[0]]])]
    while stack:
        depth = len(stack) - 1
        old = order[depth]
        new = next(stack[-1], None)
        if new is None:
            stack.pop()
            if stack:
                used.remove(assigned.pop(order[depth - 1]))
            continue
        if new in used:
            continue
        if states == max_states:
            return TopologyMatch("incomplete", None, states)
        states += 1
        if not _compatible_edges(left, right, old, new, assigned):
            continue
        assigned[old] = new
        if source.capacity_groups and not _group_projections_match(
            source, target, assigned
        ):
            del assigned[old]
            continue
        if len(assigned) == ranks:
            return TopologyMatch(
                "matched", tuple(assigned[rank] for rank in range(ranks)), states
            )
        used.add(new)
        stack.append(iter(candidates[left_colors[order[depth + 1]]]))
    return TopologyMatch("different", None, states)


def _equivalent_under_mapping(source, target, mapping):
    if source.ranks != target.ranks or len(source.links) != len(target.links):
        return False
    expected = {
        (link.source, link.target): (link.capacity, link.cost) for link in target.links
    }
    if any(
        expected.get((mapping[link.source], mapping[link.target]))
        != (link.capacity, link.cost)
        for link in source.links
    ):
        return False
    return _group_projections_match(source, target, dict(enumerate(mapping)))


def _permute_peers(index, chunks, mapping):
    peer, offset = divmod(index, chunks)
    return mapping[peer] * chunks + offset


def _relabel_custom_request(request, mapping):
    counts = [0] * len(mapping)
    sources = [()] * len(mapping)
    for rank, row in enumerate(request.output_sources):
        counts[mapping[rank]] = request.input_counts[rank]
        sources[mapping[rank]] = tuple(
            tuple(Slot(mapping[origin.rank], origin.index) for origin in contributors)
            for contributors in row
        )
    return CustomRequest(tuple(counts), tuple(sources))


def transplant_plan(plan: Plan, target: Topology, mapping: Iterable[int]) -> Plan:
    """Move a verified plan to a constraint-equivalent topology and verify it again."""
    if not isinstance(plan, Plan) or not isinstance(target, Topology):
        raise ValueError("plan transplantation requires a Plan and a target Topology")
    ranks = plan.topology.ranks
    mapping = _rank_mapping(mapping, ranks)
    if not _equivalent_under_mapping(plan.topology, target, mapping):
        raise ValueError(
            "rank mapping does not preserve the target topology constraints"
        )
    validate(plan)

    request = plan.request
    input_counts = tuple(request.input_count(ranks, rank) for rank in range(ranks))
    standard = isinstance(request, Request)
    remap_inputs = standard and request.collective in {
        Collective.ALLTOALL,
        Collective.REDUCE_SCATTER,
    }
    remap_outputs = standard and request.collective in {
        Collective.ALLGATHER,
        Collective.ALLTOALL,
    }

    def slot(original):
        index = original.index
        if remap_inputs and index < input_counts[original.rank]:
            index = _permute_peers(index, request.chunks, mapping)
        return Slot(mapping[original.rank], index)

    def operation(original):
        if isinstance(original, Transfer):
            return Transfer(slot(original.source), slot(original.target))
        return Reduce(tuple(map(slot, original.sources)), slot(original.target))

    outputs = [()] * ranks
    for rank, row in enumerate(plan.outputs):
        positions = [0] * len(row)
        for position, index in enumerate(row):
            output_position = (
                _permute_peers(position, request.chunks, mapping)
                if remap_outputs
                else position
            )
            positions[output_position] = slot(Slot(rank, index)).index
        outputs[mapping[rank]] = tuple(positions)

    if isinstance(request, CustomRequest):
        result_request = _relabel_custom_request(request, mapping)
    elif request.root is not None:
        result_request = Request(
            request.collective, request.chunks, mapping[request.root]
        )
    else:
        result_request = request

    transplanted = Plan(
        target,
        result_request,
        tuple(tuple(map(operation, row)) for row in plan.rounds),
        tuple(outputs),
    )
    validate(transplanted)
    return transplanted
