# Licensed under the MIT License.

"""Summarize topology structure without compiling a schedule."""

from collections import Counter

from .model import Topology


def _distribution(counter):
    return [
        {"value": value, "links": count}
        for value, count in sorted(counter.items())
    ]


def summarize_topology(topology):
    """Return rank, link, degree and capacity-group totals for a topology."""
    if not isinstance(topology, Topology):
        raise TypeError("summarize_topology requires a Topology instance")
    out_degree = [0] * topology.ranks
    in_degree = [0] * topology.ranks
    capacities = Counter()
    costs = Counter()
    for link in topology.links:
        out_degree[link.source] += 1
        in_degree[link.target] += 1
        capacities[link.capacity] += 1
        costs[link.cost] += 1
    return {
        "ranks": topology.ranks,
        "links": len(topology.links),
        "total_link_capacity": sum(link.capacity for link in topology.links),
        "link_capacity": {
            "minimum": min(capacities, default=0),
            "maximum": max(capacities, default=0),
            "by_value": _distribution(capacities),
        },
        "link_cost": {
            "minimum": min(costs, default=0),
            "maximum": max(costs, default=0),
            "by_value": _distribution(costs),
        },
        "out_degree": {
            "minimum": min(out_degree),
            "maximum": max(out_degree),
            "by_rank": out_degree,
        },
        "in_degree": {
            "minimum": min(in_degree),
            "maximum": max(in_degree),
            "by_rank": in_degree,
        },
        "isolated_ranks": [
            rank
            for rank in range(topology.ranks)
            if out_degree[rank] == 0 and in_degree[rank] == 0
        ],
        "capacity_groups": [
            {
                "name": group.name,
                "capacity": group.capacity,
                "links": len(group.links),
            }
            for group in topology.capacity_groups
        ],
    }
