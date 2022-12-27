# Licensed under the MIT License.

"""Build planning groups from the captured GPU memory NUMA affiliations."""

import re
from collections import defaultdict
from collections.abc import Iterable

from .hierarchy import RankGroup
from .planner import _Routes
from .topology_import import ImportedNvidiaTopology
from .topology_selection import select_topology_ranks


def _round_trip_cost(routes, costs, candidate):
    total = 0
    for reverse in (False, True):
        tree = routes.tree(candidate, reverse=reverse, require_all=False)
        if len(tree.order) != routes.ranks:
            return None
        distances = {candidate: 0}
        for child in tree.order[1:]:
            parent = tree.parent[child]
            edge = (child, parent) if reverse else (parent, child)
            distances[child] = distances[parent] + costs[edge]
            total += distances[child]
    return total


def numa_rank_groups(
    imported: ImportedNvidiaTopology, *, leaders: Iterable[str] = ()
) -> tuple[RankGroup, ...]:
    """Group ranks by memory NUMA node and select bidirectionally reachable leaders.

    Override a node's leader by including one of its GPU labels in `leaders`.
    Otherwise minimize the summed shortest-path cost to and from local peers.
    Ties follow the selected communicator rank order.
    """
    if not isinstance(imported, ImportedNvidiaTopology):
        raise TypeError("NUMA grouping requires an ImportedNvidiaTopology")
    if len(imported.affinities) != len(imported.gpu_labels):
        raise ValueError("NUMA grouping requires affinity records for every GPU")
    if isinstance(leaders, str):
        raise TypeError("NUMA leaders must be a sequence of GPU labels")

    by_node, node_of = defaultdict(list), {}
    for rank, (label, affinity) in enumerate(
        zip(imported.gpu_labels, imported.affinities, strict=True)
    ):
        memory_node = affinity.numa_affinity
        if not re.fullmatch(r"[0-9]+", memory_node or ""):
            raise ValueError(f"GPU {label!r} must report one memory NUMA node")
        node = int(memory_node)
        by_node[node].append(rank)
        node_of[label] = node, rank

    overrides = {}
    for label in leaders:
        if not isinstance(label, str) or label not in node_of:
            raise ValueError(f"unknown NUMA leader {label!r}")
        node, rank = node_of[label]
        if node in overrides:
            raise ValueError(f"NUMA node {node} has multiple selected leaders")
        overrides[node] = rank

    groups = []
    for node, members in sorted(by_node.items()):
        local = select_topology_ranks(imported.topology, members)
        routes = _Routes(local)
        costs = {(link.source, link.target): link.cost for link in local.links}
        candidates = (
            (members.index(overrides[node]),)
            if node in overrides
            else range(len(members))
        )
        scored = [
            (cost, members[rank])
            for rank in candidates
            if (cost := _round_trip_cost(routes, costs, rank)) is not None
        ]
        if not scored:
            raise ValueError(
                f"NUMA node {node} needs a leader with routes to and from all members"
            )
        _, leader = min(scored)
        groups.append(RankGroup(leader, tuple(members)))
    return tuple(groups)
