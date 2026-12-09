# Licensed under the MIT License.

"""Take a directed topology induced by an ordered set of active ranks."""

from collections.abc import Iterable

from .model import CapacityGroup, Link, Topology, _integer


def _topology_with_retained_links(ranks, previous_groups, links):
    groups = []
    for group in previous_groups:
        selected = tuple(
            (links[pair].source, links[pair].target)
            for pair in group.links
            if pair in links
        )
        if selected:
            groups.append(CapacityGroup(group.name, group.capacity, selected))
    return Topology(ranks, tuple(links.values()), tuple(groups))


def select_topology_ranks(topology: Topology, ranks: Iterable[int]) -> Topology:
    """Retain links and group limits between the selected ranks in their new order."""
    if not isinstance(topology, Topology):
        raise TypeError("topology selection requires a Topology")
    old_to_new = {}
    for new, old in enumerate(ranks):
        _integer(old, "selected rank", 0)
        if old >= topology.ranks:
            raise ValueError(f"selected rank {old} is outside the topology")
        if old in old_to_new:
            raise ValueError(f"topology selection repeats rank {old}")
        old_to_new[old] = new
    if not old_to_new:
        raise ValueError("topology selection requires at least one rank")

    links = {
        (link.source, link.target): Link(
            old_to_new[link.source], old_to_new[link.target], link.capacity, link.cost
        )
        for link in topology.links
        if link.source in old_to_new and link.target in old_to_new
    }
    return _topology_with_retained_links(
        len(old_to_new), topology.capacity_groups, links
    )
