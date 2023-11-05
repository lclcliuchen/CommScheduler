# Licensed under the MIT License.

"""Collective planning across alternative fabrics with the same rank order."""

from collections.abc import Mapping
from dataclasses import dataclass, replace

from .bounds import (
    DEFAULT_BOUND_WORK_ITEMS,
    CollectiveBounds,
    certify_bounds,
    validate_bounds,
)
from .check import PlanStats, validate
from .model import CapacityGroup, CustomRequest, Link, Plan, Request, Topology
from .planner import compile_plan


@dataclass(frozen=True, slots=True)
class LinkLimit:
    link: Link
    capacity_variants: tuple[str, ...]
    cost_variants: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MissingLink:
    edge: tuple[int, int]
    missing_from: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CapacityGroupSource:
    variant: str
    group: str


@dataclass(frozen=True, slots=True)
class GroupLimit:
    group: CapacityGroup
    limiting_groups: tuple[CapacityGroupSource, ...]


@dataclass(frozen=True, slots=True)
class VariantTopologyReport:
    topology: Topology
    link_limits: tuple[LinkLimit, ...]
    missing_links: tuple[MissingLink, ...]
    group_limits: tuple[GroupLimit, ...] = ()


@dataclass(frozen=True, slots=True)
class VariantBounds:
    common: CollectiveBounds
    by_variant: tuple[tuple[str, CollectiveBounds], ...]


def _ordered_variants(variants):
    if not isinstance(variants, Mapping) or not variants:
        raise ValueError("provide a nonempty mapping of named topology variants")
    ranks = None
    for name, topology in variants.items():
        if not isinstance(name, str) or not name or name != name.strip():
            raise ValueError(
                "variant names must be nonempty with no surrounding whitespace"
            )
        if not isinstance(topology, Topology):
            raise ValueError(f"variant {name!r} must be a Topology")
        if ranks is None:
            ranks = topology.ranks
        elif topology.ranks != ranks:
            raise ValueError("topology variants must use the same number of ranks")
    return tuple(sorted(variants.items()))


def _edge_records(topology):
    return {(link.source, link.target): link for link in topology.links}


def _project_shared_groups(variants, common):
    for name, topology in variants:
        for group in topology.capacity_groups:
            edges = tuple(edge for edge in group.links if edge in common)
            if edges:
                yield name, group, edges


def _intersect(variants):
    by_variant = [_edge_records(topology) for _, topology in variants]
    common = set(by_variant[0]).intersection(*by_variant[1:])
    links = []
    for edge in sorted(common):
        records = [table[edge] for table in by_variant]
        links.append(
            Link(
                *edge,
                capacity=min(link.capacity for link in records),
                cost=max(link.cost for link in records),
            )
        )

    group_limits = {}
    for _, group, edges in _project_shared_groups(variants, common):
        group_limits[edges] = min(
            group_limits.get(edges, group.capacity), group.capacity
        )
    groups = tuple(
        CapacityGroup(f"shared-{index}", capacity, edges)
        for index, (edges, capacity) in enumerate(sorted(group_limits.items()))
    )
    return Topology(variants[0][1].ranks, tuple(links), groups)


def intersect_topologies(variants: Mapping[str, Topology]) -> Topology:
    """Build the topology whose round loads satisfy every named variant.

    Rank indices must refer to the same devices in each input. Common links
    use the smallest capacity and largest declared routing cost. Shared
    groups retain their limits on the surviving links, even for a single
    remaining link. Identical projected groups use the smallest limit.
    """
    return _intersect(_ordered_variants(variants))


def inspect_variant_topologies(
    variants: Mapping[str, Topology],
) -> VariantTopologyReport:
    """Trace common link and shared limits to the original fabric declarations."""
    ordered = _ordered_variants(variants)
    common = _intersect(ordered)
    by_variant = {name: _edge_records(topology) for name, topology in ordered}
    links = _edge_records(common)
    limits = tuple(
        LinkLimit(
            link,
            tuple(
                name
                for name, table in by_variant.items()
                if table[edge].capacity == link.capacity
            ),
            tuple(
                name
                for name, table in by_variant.items()
                if table[edge].cost == link.cost
            ),
        )
        for edge, link in links.items()
    )
    removed = set().union(*by_variant.values()).difference(links)
    missing = tuple(
        MissingLink(
            edge, tuple(name for name, table in by_variant.items() if edge not in table)
        )
        for edge in sorted(removed)
    )
    source_groups = {group.links: [] for group in common.capacity_groups}
    common_groups = {group.links: group for group in common.capacity_groups}
    for name, group, edges in _project_shared_groups(ordered, links):
        if common_groups[edges].capacity == group.capacity:
            source_groups[edges].append(CapacityGroupSource(name, group.name))
    group_limits = tuple(
        GroupLimit(group, tuple(source_groups[group.links]))
        for group in common.capacity_groups
    )
    return VariantTopologyReport(common, limits, missing, group_limits)


def _validate_across(plan, variants):
    if not isinstance(plan, Plan):
        raise ValueError("variant validation requires a Plan")
    if plan.topology.ranks != variants[0][1].ranks:
        raise ValueError("the plan and variants must use the same number of ranks")
    reports = {}
    for name, topology in variants:
        try:
            reports[name] = validate(replace(plan, topology=topology))
        except ValueError as error:
            raise ValueError(f"variant {name!r}: {error}") from error
    return reports


def validate_across_variants(
    plan: Plan, variants: Mapping[str, Topology]
) -> dict[str, PlanStats]:
    """Verify the same rounds and collective outputs on each original fabric."""
    return _validate_across(plan, _ordered_variants(variants))


def plan_for_variants(
    variants: Mapping[str, Topology],
    request: Request | CustomRequest,
    *,
    routing: str = "cost",
    max_rounds: int | None = None,
    timeout_ms: int | None = None,
) -> Plan:
    """Compile one fixed schedule and verify it against every supplied fabric."""
    if not isinstance(request, (Request, CustomRequest)):
        raise ValueError("variant planning requires a collective request")
    ordered = _ordered_variants(variants)
    plan = compile_plan(
        _intersect(ordered),
        request,
        routing=routing,
        max_rounds=max_rounds,
        timeout_ms=timeout_ms,
    )
    _validate_across(plan, ordered)
    return plan


def certify_variant_bounds(
    variants: Mapping[str, Topology],
    request: Request | CustomRequest,
    *,
    max_work_items: int = DEFAULT_BOUND_WORK_ITEMS,
) -> VariantBounds:
    """Certify round bounds for the common fabric and each original fabric.

    The work limit applies to each certificate. Each transfer-cost bound
    uses the routing costs of its corresponding topology.
    """
    ordered = _ordered_variants(variants)
    common = certify_bounds(_intersect(ordered), request, max_work_items=max_work_items)
    separate = tuple(
        (name, certify_bounds(topology, request, max_work_items=max_work_items))
        for name, topology in ordered
    )
    return VariantBounds(common, separate)


def validate_variant_bounds(
    variants: Mapping[str, Topology],
    request: Request | CustomRequest,
    bounds: VariantBounds,
    *,
    max_work_items: int = DEFAULT_BOUND_WORK_ITEMS,
) -> None:
    """Check the common and per-variant certificates against their fabrics."""
    if not isinstance(bounds, VariantBounds):
        raise ValueError("expected a VariantBounds report")
    ordered = _ordered_variants(variants)
    if tuple(name for name, _ in bounds.by_variant) != tuple(
        name for name, _ in ordered
    ):
        raise ValueError("variant certificates do not match the named fabrics")
    validate_bounds(
        _intersect(ordered), request, bounds.common, max_work_items=max_work_items
    )
    for (name, topology), (_, certificate) in zip(
        ordered, bounds.by_variant, strict=True
    ):
        try:
            validate_bounds(
                topology, request, certificate, max_work_items=max_work_items
            )
        except (ValueError, TypeError) as error:
            raise ValueError(f"variant {name!r}: {error}") from error
