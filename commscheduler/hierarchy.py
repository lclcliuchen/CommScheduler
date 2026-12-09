# Licensed under the MIT License.

"""Plan collectives across a partition of ranks with explicit leaders."""

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import chain

from .check import validate
from .io import _array, _record
from .model import Collective, Link, Plan, Request, Topology, _integer
from .planner import _Builder, _gather_reduce, _multicast, _Routes, _Tree

HIERARCHY_FORMAT = "commscheduler.hierarchy/v2"


@dataclass(frozen=True, slots=True)
class RankGroup:
    """An intragroup rank set and the leader that represents it."""

    leader: int
    members: tuple[int, ...]

    def __post_init__(self):
        _integer(self.leader, "group leader", 0)
        members = tuple(self.members)
        for rank in members:
            _integer(rank, "group member rank", 0)
        if not members:
            raise ValueError("rank group must contain at least one member")
        if len(set(members)) != len(members):
            raise ValueError(f"group led by rank {self.leader} repeats a member")
        if self.leader not in members:
            raise ValueError(f"group leader {self.leader} must belong to its group")
        object.__setattr__(self, "members", tuple(sorted(members)))


def hierarchy_document(groups: Iterable[RankGroup]) -> dict:
    """Write the ordered rank groups accepted by hierarchy-aware planners."""
    return {
        "format": HIERARCHY_FORMAT,
        "groups": [
            {"leader": group.leader, "members": list(group.members)} for group in groups
        ],
    }


def read_hierarchy(value) -> tuple[RankGroup, ...]:
    """Read a hierarchy document with leader and member rank IDs."""
    document = _record(value, "hierarchy", ("format", "groups"))
    if document["format"] != HIERARCHY_FORMAT:
        raise ValueError(f"expected hierarchy format {HIERARCHY_FORMAT}")
    groups = []
    for entry in _array(document["groups"], "rank groups"):
        group = _record(entry, "rank group", ("leader", "members"))
        members = _array(group["members"], "rank group members")
        groups.append(RankGroup(group["leader"], tuple(members)))
    return tuple(groups)


def _partition(topology: Topology, groups: Iterable[RankGroup]) -> dict[int, int]:
    owners = {}
    for group in groups:
        if not isinstance(group, RankGroup):
            raise ValueError("hierarchy must contain RankGroup records")
        for rank in group.members:
            if rank >= topology.ranks:
                raise ValueError(f"group member rank {rank} is outside the topology")
            if rank in owners:
                raise ValueError(f"rank {rank} belongs to more than one group")
            owners[rank] = group.leader
    missing = sorted(set(range(topology.ranks)) - owners.keys())
    if missing:
        raise ValueError(f"rank groups do not cover ranks {missing}")
    return owners


def _intragroup_tree(routes, group, leader, *, reverse):
    tree = routes.tree(leader, reverse=reverse, require_all=False)
    members = group.members
    if len(tree.order) != len(members):
        missing = sorted(set(members) - {members[index] for index in tree.order})
        direction = "cannot receive from" if reverse else "cannot reach"
        raise ValueError(
            f"group leader {group.leader} {direction} members {missing} within its group"
        )
    return _Tree(
        {members[child]: members[parent] for child, parent in tree.parent.items()},
        tuple(members[index] for index in tree.order),
    )


def _intragroup_routes(topology, groups, owners):
    links = {group.leader: [] for group in groups}
    for link in topology.links:
        leader = owners[link.source]
        if leader == owners[link.target]:
            links[leader].append(link)

    inbound, outbound = {}, {}
    for group in groups:
        identifiers = {rank: index for index, rank in enumerate(group.members)}
        local = Topology(
            len(group.members),
            tuple(
                Link(
                    identifiers[link.source],
                    identifiers[link.target],
                    link.capacity,
                    link.cost,
                )
                for link in links[group.leader]
            ),
        )
        routes = _Routes(local)
        local_leader = identifiers[group.leader]
        inbound[group.leader] = _intragroup_tree(
            routes, group, local_leader, reverse=True
        )
        outbound[group.leader] = _intragroup_tree(
            routes, group, local_leader, reverse=False
        )
    return inbound, outbound


def _intergroup_tree(routes, root, leaders, *, reverse):
    tree = routes.tree(root, reverse=reverse, require_all=False)
    missing = [
        leader for leader in leaders if leader != root and leader not in tree.parent
    ]
    if missing:
        direction = "cannot receive from" if reverse else "cannot reach"
        raise ValueError(f"intergroup leader {root} {direction} leaders {missing}")

    # Keep the union of paths between this root and the other leaders.
    active = {root}
    for leader in leaders:
        while leader not in active:
            active.add(leader)
            leader = tree.parent[leader]
    return _Tree(
        {rank: tree.parent[rank] for rank in active if rank != root},
        tuple(rank for rank in tree.order if rank in active),
    )


def _reduce_partials(builder, tree, partials):
    pending = {rank: [] for rank in tree.order}
    for leader, partial in partials.items():
        pending[leader].append(partial)
    for rank in reversed(tree.order[1:]):
        parent = tree.parent[rank]
        pending[parent].append(builder.transfer(builder.reduce(pending[rank]), parent))
    return builder.reduce(pending[tree.order[0]])


def _reduce_chunk(builder, inbound, intergroup_tree, index):
    partials = {
        leader: _gather_reduce(builder, tree, index) for leader, tree in inbound.items()
    }
    return _reduce_partials(builder, intergroup_tree, partials)


def _finish_allreduce(builder, groups, local_out, remote_out, aggregate):
    copies = _multicast(builder, remote_out, aggregate)
    for group in groups:
        tree = local_out[group.leader]
        for rank in tree.order[1:]:
            if rank not in copies:
                copies[rank] = builder.transfer(copies[tree.parent[rank]], rank)
    return copies


def _path(routes, source, target):
    tree = routes.tree(source, require_all=False)
    if source != target and target not in tree.parent:
        return None
    return tuple(tree.path_to(target))


def _compile_hierarchical_exchange(topology, request, owners, fallback):
    ranks = range(topology.ranks)
    local = _Routes(
        Topology(
            topology.ranks,
            tuple(
                link
                for link in topology.links
                if owners[link.source] == owners[link.target]
            ),
        )
    )
    network = _Routes(topology)
    collect = tuple(_path(local, rank, owners[rank]) for rank in ranks)
    distribute = tuple(_path(local, owners[rank], rank) for rank in ranks)

    def route(source, target):
        origin, destination = owners[source], owners[target]
        if origin == destination:
            segments = (("intragroup", _path(local, source, target)),)
        else:
            segments = (
                ("source-to-leader", collect[source]),
                ("leader-to-leader", _path(network, origin, destination)),
                ("leader-to-target", distribute[target]),
            )
        for phase, peers in segments:
            if peers is not None:
                continue
            if fallback == "error":
                raise ValueError(
                    f"alltoall rank {source} to rank {target} has no {phase} path"
                )
            path = _path(network, source, target)
            if path is None:
                raise ValueError(
                    f"alltoall rank {source} cannot reach rank {target} on the directed topology"
                )
            return path
        return tuple(chain.from_iterable(peers for _, peers in segments))

    # The final offset is ordered by original source rank. Each route carries
    # the sending rank's slice for this destination through its actual peers.
    builder = _Builder(topology, request)
    outputs = [[] for _ in ranks]
    for source in ranks:
        for target in ranks:
            path = route(source, target)
            for chunk in range(request.chunks):
                value = builder.input(source, target * request.chunks + chunk)
                for peer in path:
                    value = builder.transfer(value, peer)
                outputs[target].append(value.slot.index)
    plan = Plan(topology, request, builder.rounds, outputs)
    validate(plan)
    return plan


def compile_hierarchical_plan(
    topology: Topology,
    request: Request,
    groups: Iterable[RankGroup],
    *,
    fallback: str = "global",
) -> Plan:
    """Compile a capacity-limited collective across rank groups.

    All-to-all uses the global graph for an unavailable group path unless
    `fallback="error"` requests strict hierarchy routing.
    """
    if not isinstance(request, Request) or request.collective not in {
        Collective.ALLREDUCE,
        Collective.ALLTOALL,
        Collective.REDUCE_SCATTER,
    }:
        raise ValueError(
            "hierarchical planning supports allreduce, alltoall and reduce-scatter"
        )
    if fallback not in ("global", "error"):
        raise ValueError("alltoall fallback must be 'global' or 'error'")

    groups = tuple(groups)
    owners = _partition(topology, groups)
    if request.collective is Collective.ALLTOALL:
        return _compile_hierarchical_exchange(topology, request, owners, fallback)
    groups = tuple(sorted(groups, key=lambda group: group.leader))
    leaders = tuple(group.leader for group in groups)
    local_in, local_out = _intragroup_routes(topology, groups, owners)
    routes = _Routes(topology)
    intergroup_in = {}
    intergroup_out = {}
    builder = _Builder(topology, request)
    outputs = [[] for _ in range(topology.ranks)]

    if request.collective is Collective.ALLREDUCE:
        for index in range(request.chunks):
            root = leaders[index % len(leaders)]
            if root not in intergroup_in:
                intergroup_in[root] = _intergroup_tree(
                    routes, root, leaders, reverse=True
                )
                intergroup_out[root] = _intergroup_tree(
                    routes, root, leaders, reverse=False
                )
            aggregate = _reduce_chunk(builder, local_in, intergroup_in[root], index)
            copies = _finish_allreduce(
                builder, groups, local_out, intergroup_out[root], aggregate
            )
            for rank in range(topology.ranks):
                outputs[rank].append(copies[rank].slot.index)
    else:
        for owner in range(topology.ranks):
            root = owners[owner]
            if root not in intergroup_in:
                intergroup_in[root] = _intergroup_tree(
                    routes, root, leaders, reverse=True
                )
            path = tuple(local_out[root].path_to(owner))
            for chunk in range(request.chunks):
                index = owner * request.chunks + chunk
                aggregate = _reduce_chunk(builder, local_in, intergroup_in[root], index)
                for peer in path:
                    aggregate = builder.transfer(aggregate, peer)
                outputs[owner].append(aggregate.slot.index)

    plan = Plan(topology, request, builder.rounds, outputs)
    validate(plan)
    return plan
