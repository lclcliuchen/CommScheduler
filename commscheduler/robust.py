# Licensed under the MIT License.

"""Collective planning across alternative fabrics with the same rank order."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace

from .bounds import (
    DEFAULT_BOUND_WORK_ITEMS,
    CollectiveBounds,
    certify_bounds,
    validate_bounds,
)
from .check import PlanStats, validate
from .model import CapacityGroup, CustomRequest, Link, Plan, Request, Topology
from .performance import (
    DEFAULT_COST_WORK_ITEMS,
    PerformanceProfile,
    PlanCost,
    _Analysis,
    _collective_key,
    _CostWorkLimit,
    _service,
    _UnalignedCount,
    _width,
)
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


@dataclass(frozen=True, slots=True)
class VariantPlanCost:
    by_variant: tuple[tuple[str, PlanCost], ...]

    @property
    def worst_duration_ns(self) -> int:
        return max(cost.duration_ns for _, cost in self.by_variant)

    @property
    def limiting_variants(self) -> tuple[str, ...]:
        duration = self.worst_duration_ns
        return tuple(
            name for name, cost in self.by_variant if cost.duration_ns == duration
        )


@dataclass(frozen=True, slots=True)
class VariantCostCandidate:
    estimate: VariantPlanCost | None
    incompatible: str | None = None


@dataclass(frozen=True, slots=True)
class VariantCostSelection:
    selected_index: int | None
    plan: Plan | None
    candidates: tuple[VariantCostCandidate, ...]


@dataclass(frozen=True, slots=True)
class VariantRouteCandidate:
    plan: Plan
    from_common_topology: bool
    profile_names: tuple[str, ...]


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


def _ordered_profiles(profiles):
    if not isinstance(profiles, Mapping) or not profiles:
        raise ValueError("provide a nonempty mapping of named performance profiles")
    if any(
        not isinstance(profile, PerformanceProfile) for profile in profiles.values()
    ):
        raise ValueError("each named fabric requires a PerformanceProfile")
    ordered = _ordered_variants(
        {name: profile.topology for name, profile in profiles.items()}
    )
    return tuple((name, profiles[name]) for name, _ in ordered)


def _profile_analyses(profiles, max_work_items):
    return tuple(
        (name, _Analysis(profile, max_work_items))
        for name, profile in _ordered_profiles(profiles)
    )


def _price_across(plan, analyses, count, elements_per_chunk, element_bytes):
    if not isinstance(plan, Plan):
        raise ValueError("variant cost estimation requires a Plan")
    if plan.topology.ranks != analyses[0][1].profile.topology.ranks:
        raise ValueError("the plan and profiles must use the same number of ranks")
    estimates = []
    for name, analysis in analyses:
        try:
            cost = analysis.measure(
                replace(plan, topology=analysis.profile.topology),
                count=count,
                elements_per_chunk=elements_per_chunk,
                element_bytes=element_bytes,
            )
        except _CostWorkLimit:
            raise
        except (ValueError, TypeError) as error:
            raise ValueError(f"variant {name!r}: {error}") from error
        estimates.append((name, cost))
    return VariantPlanCost(tuple(estimates))


def estimate_variant_costs(
    plan: Plan,
    profiles: Mapping[str, PerformanceProfile],
    *,
    count: int | None = None,
    elements_per_chunk: int | None = None,
    element_bytes: int,
    max_work_items: int = DEFAULT_COST_WORK_ITEMS,
) -> VariantPlanCost:
    """Price a fixed schedule using each fabric's original timing resources."""
    analyses = _profile_analyses(profiles, max_work_items)
    return _price_across(plan, analyses, count, elements_per_chunk, element_bytes)


def select_variant_plan(
    plans: Iterable[Plan],
    profiles: Mapping[str, PerformanceProfile],
    *,
    count: int | None = None,
    elements_per_chunk: int | None = None,
    element_bytes: int,
    max_work_items: int = DEFAULT_COST_WORK_ITEMS,
) -> VariantCostSelection:
    """Select the smallest worst-fabric estimate across compatible schedules.

    Ties retain input order. Each fabric's analysis budget covers the entire
    search. Incompatible candidates retain their reason for rejection.
    """
    analyses = _profile_analyses(profiles, max_work_items)
    contract = None
    selected_index = selected = best = None
    candidates = []
    for index, plan in enumerate(plans):
        for _, analysis in analyses:
            analysis.budget.use(1)
        if not isinstance(plan, Plan):
            raise ValueError("variant selection requires Plan records")
        key = _collective_key(plan.request)
        if contract is None:
            contract = key
        elif key != contract:
            raise ValueError(
                "variant candidates must implement the same collective contract"
            )
        try:
            _width(plan.request, count, elements_per_chunk, element_bytes)
        except _UnalignedCount as error:
            candidates.append(VariantCostCandidate(None, str(error)))
            continue
        try:
            estimate = _price_across(
                plan, analyses, count, elements_per_chunk, element_bytes
            )
        except _CostWorkLimit:
            raise
        except ValueError as error:
            candidates.append(VariantCostCandidate(None, str(error)))
            continue
        candidates.append(VariantCostCandidate(estimate))
        duration = estimate.worst_duration_ns
        if best is None or duration < best:
            selected_index, selected, best = index, plan, duration
    if not candidates:
        raise ValueError("variant selection needs at least one candidate plan")
    return VariantCostSelection(selected_index, selected, tuple(candidates))


def _time_weighted_topology(common, profile, chunk_bytes):
    edge_times = {
        (link.source, link.target): _service(
            chunk_bytes, link.startup_ns, link.bytes_per_second
        )
        for link in profile.links
    }
    group_times = {
        group.name: _service(chunk_bytes, group.startup_ns, group.bytes_per_second)
        for group in profile.groups
    }
    groups_by_link = profile.topology.groups_by_link()
    links = []
    for link in common.links:
        edge = link.source, link.target
        service = max(
            (edge_times[edge], *(group_times[g.name] for g in groups_by_link[edge]))
        )
        links.append(replace(link, cost=service + profile.round_overhead_ns))
    return replace(common, links=tuple(links))


def propose_variant_plans(
    profiles: Mapping[str, PerformanceProfile],
    request: Request | CustomRequest,
    *,
    count: int | None = None,
    elements_per_chunk: int | None = None,
    element_bytes: int,
) -> tuple[VariantRouteCandidate, ...]:
    """Propose distinct common schedules, guided by each fabric's rates."""
    if not isinstance(request, (Request, CustomRequest)):
        raise ValueError("variant planning requires a collective request")
    ordered_profiles = _ordered_profiles(profiles)
    variants = tuple((name, profile.topology) for name, profile in ordered_profiles)
    common = _intersect(variants)
    chunk_bytes = (
        _width(request, count, elements_per_chunk, element_bytes) * element_bytes
    )
    baseline = compile_plan(common, request, routing="compare")
    baseline_key = baseline.rounds, baseline.outputs
    candidates = {baseline_key: (baseline, [])}
    for name, profile in ordered_profiles:
        weighted = _time_weighted_topology(common, profile, chunk_bytes)
        plan = replace(compile_plan(weighted, request), topology=common)
        key = plan.rounds, plan.outputs
        if key not in candidates:
            candidates[key] = plan, []
        candidates[key][1].append(name)
    return tuple(
        VariantRouteCandidate(plan, key == baseline_key, tuple(names))
        for key, (plan, names) in candidates.items()
    )
