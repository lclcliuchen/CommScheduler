# Licensed under the MIT License.

"""Select and price schedules for deployment on named fabric variants."""

from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass, replace

from .model import Plan, _integer
from .performance import (
    DEFAULT_COST_WORK_ITEMS,
    PerformanceProfile,
    PlanCost,
    _Analysis,
    _Budget,
    _collective_key,
    _CostWorkLimit,
    _UnalignedCount,
    _width,
)
from .robust import _ordered_profiles


@dataclass(frozen=True, slots=True)
class VariantPortfolioQuote:
    variant: str
    duration_ns: int | None
    incompatible: str | None = None


@dataclass(frozen=True, slots=True)
class VariantPortfolioCandidate:
    name: str
    plan: Plan
    quotes: tuple[VariantPortfolioQuote, ...]


@dataclass(frozen=True, slots=True)
class VariantPortfolioAssignment:
    variant: str
    candidate: str
    duration_ns: int
    plan: Plan


@dataclass(frozen=True, slots=True)
class VariantPortfolioSelection:
    status: str
    max_plans: int
    candidates: tuple[VariantPortfolioCandidate, ...]
    selected: tuple[str, ...] = ()
    assignments: tuple[VariantPortfolioAssignment, ...] = ()
    uncovered_variants: tuple[str, ...] = ()
    detail: str | None = None

    @property
    def worst_duration_ns(self) -> int | None:
        return max((entry.duration_ns for entry in self.assignments), default=None)


def _candidate_plans(plans, ranks):
    candidates = tuple(plans.items())
    contract = None
    for name, plan in candidates:
        if not isinstance(name, str) or not name or name != name.strip():
            raise ValueError(
                "candidate names must be nonempty with no surrounding whitespace"
            )
        if not isinstance(plan, Plan):
            raise ValueError(f"candidate {name!r} must be a Plan")
        if plan.topology.ranks != ranks:
            raise ValueError(
                f"candidate {name!r} must use the same ranks as the profiles"
            )
        key = _collective_key(plan.request)
        if contract is None:
            contract = key
        elif key != contract:
            raise ValueError(
                "portfolio candidates must implement the same collective contract"
            )
    return tuple(sorted(candidates))


def _rebind(plan, topology, work):
    work.use(len(plan.rounds) + len(plan.outputs))
    work.use(sum(map(len, plan.rounds)) + sum(map(len, plan.outputs)))
    return replace(plan, topology=topology)


def _quote(name, analysis, plan, size, work):
    try:
        cost = analysis.measure(_rebind(plan, analysis.profile.topology, work), **size)
    except _CostWorkLimit:
        raise
    except (ValueError, TypeError) as error:
        return VariantPortfolioQuote(name, None, str(error))
    return VariantPortfolioQuote(name, cost.duration_ns)


def _budgeted_analysis(profile, work):
    analysis = _Analysis(profile, work.maximum)
    work.use(analysis.topology_work)
    analysis.budget = work
    return analysis


def _quote_matrix(plans, ordered, size, work):
    if not isinstance(plans, Mapping) or not plans:
        raise ValueError("provide a nonempty mapping of named candidate plans")
    work.use(len(plans) * len(ordered))
    candidates = _candidate_plans(plans, ordered[0][1].topology.ranks)
    quotes = {name: [] for name, _ in candidates}
    unaligned = {}
    for name, plan in candidates:
        try:
            _width(plan.request, **size)
        except _UnalignedCount as error:
            unaligned[name] = str(error)
    for variant, profile in ordered:
        analysis = _budgeted_analysis(profile, work)
        for name, plan in candidates:
            if name in unaligned:
                quote = VariantPortfolioQuote(variant, None, unaligned[name])
            else:
                quote = _quote(variant, analysis, plan, size, work)
            quotes[name].append(quote)
    return tuple(
        VariantPortfolioCandidate(name, plan, tuple(quotes[name]))
        for name, plan in candidates
    )


def quote_variant_portfolio(
    plans: Mapping[str, Plan],
    profiles: Mapping[str, PerformanceProfile],
    *,
    count: int | None = None,
    elements_per_chunk: int | None = None,
    element_bytes: int,
    max_work_items: int = DEFAULT_COST_WORK_ITEMS,
) -> tuple[VariantPortfolioCandidate, ...]:
    """Validate and price each candidate separately on each original fabric.

    Candidates use the same rank identities and implement one collective call
    with potentially different aligned chunk counts. Names use sorted order. An
    incompatible candidate retains a reason for each affected fabric. One work
    budget covers the full matrix, including plan validation and resource loads.
    """
    size = dict(
        count=count, elements_per_chunk=elements_per_chunk, element_bytes=element_bytes
    )
    return _quote_matrix(
        plans, _ordered_profiles(profiles), size, _Budget(max_work_items)
    )


def _minimum_cover(masks, full, limit, work):
    work.use(len(masks))
    by_mask = {}
    covered = repeated = 0
    for index, mask in enumerate(masks):
        if mask == full:
            return (index,)
        if mask and mask not in by_mask:
            by_mask[mask] = index
            repeated |= covered & mask
            covered |= mask
    if covered != full or limit == 1:
        return None

    # A fabric with only one available coverage set forces that candidate.
    unique = covered ^ repeated
    mandatory = []
    already_covered = 0
    for mask, index in by_mask.items():
        if mask & unique:
            mandatory.append(index)
            already_covered |= mask
    if len(mandatory) > limit:
        return None
    uncovered = full ^ already_covered
    limit -= len(mandatory)
    if not uncovered:
        return tuple(mandatory)
    if limit == 0:
        return None

    # Later candidates see the same choices from equal coverage, so only the
    # smallest and then earliest selection for each mask can lead to an optimum.
    covers = {0: ()}
    seen = set()
    for mask, index in by_mask.items():
        mask &= uncovered
        if not mask or mask in seen:
            continue
        seen.add(mask)
        work.use(len(covers))
        for covered, prior in tuple(covers.items()):
            combined = covered | mask
            if combined == covered or len(prior) == limit:
                continue
            work.use(len(prior) + 1)
            proposal = (*prior, index)
            existing = covers.get(combined)
            if existing is None or (len(proposal), proposal) < (
                len(existing),
                existing,
            ):
                covers[combined] = proposal
    remainder = covers.get(uncovered)
    return tuple(sorted((*mandatory, *remainder))) if remainder is not None else None


def _cover_at(candidates, variant_count, cap, max_plans, work):
    work.use(len(candidates) * variant_count)
    masks = tuple(
        sum(
            1 << index
            for index, quote in enumerate(row.quotes)
            if quote.duration_ns is not None and quote.duration_ns <= cap
        )
        for row in candidates
    )
    return _minimum_cover(masks, (1 << variant_count) - 1, max_plans, work)


def select_variant_portfolio(
    plans: Mapping[str, Plan],
    profiles: Mapping[str, PerformanceProfile],
    *,
    max_plans: int,
    count: int | None = None,
    elements_per_chunk: int | None = None,
    element_bytes: int,
    max_work_items: int = DEFAULT_COST_WORK_ITEMS,
) -> VariantPortfolioSelection:
    """Choose a bounded set of schedules for deployments with known fabrics.

    Minimize the worst assigned duration, then the number of resident plans,
    then the ordered candidate names. Each assignment carries a plan rebound
    to the exact fabric that was verified during pricing. The work budget
    covers pricing and the finite coverage search.
    """
    _integer(max_plans, "max_plans", 1)
    ordered = _ordered_profiles(profiles)
    work = _Budget(max_work_items)
    size = dict(
        count=count, elements_per_chunk=elements_per_chunk, element_bytes=element_bytes
    )
    candidates = _quote_matrix(plans, ordered, size, work)
    work.use(len(candidates) * len(ordered))
    prices = [
        [
            row.quotes[index].duration_ns
            for row in candidates
            if row.quotes[index].duration_ns is not None
        ]
        for index in range(len(ordered))
    ]
    uncovered = tuple(
        name
        for (name, _), durations in zip(ordered, prices, strict=True)
        if not durations
    )
    if uncovered:
        return VariantPortfolioSelection(
            "infeasible",
            max_plans,
            candidates,
            uncovered_variants=uncovered,
            detail="some fabrics have no compatible candidate",
        )

    durations = sorted({duration for row in prices for duration in row})
    lower = bisect_left(durations, max(map(min, prices)))
    upper = len(durations) - 1
    selected = _cover_at(candidates, len(ordered), durations[upper], max_plans, work)
    if selected is None:
        return VariantPortfolioSelection(
            "infeasible",
            max_plans,
            candidates,
            detail="no set within max_plans covers every fabric",
        )
    while lower < upper:
        middle = (lower + upper) // 2
        covering = _cover_at(
            candidates, len(ordered), durations[middle], max_plans, work
        )
        if covering is None:
            lower = middle + 1
        else:
            upper = middle
            selected = covering

    choices = tuple(candidates[index] for index in selected)
    assignments = []
    for index, (variant, profile) in enumerate(ordered):
        price, name, plan = min(
            (row.quotes[index].duration_ns, row.name, row.plan)
            for row in choices
            if row.quotes[index].duration_ns is not None
        )
        assignments.append(
            VariantPortfolioAssignment(
                variant, name, price, _rebind(plan, profile.topology, work)
            )
        )
    return VariantPortfolioSelection(
        "optimal",
        max_plans,
        candidates,
        tuple(row.name for row in choices),
        tuple(assignments),
    )


def validate_variant_assignments(
    selection: VariantPortfolioSelection,
    profiles: Mapping[str, PerformanceProfile],
    *,
    count: int | None = None,
    elements_per_chunk: int | None = None,
    element_bytes: int,
    max_work_items: int = DEFAULT_COST_WORK_ITEMS,
) -> dict[str, PlanCost]:
    """Verify the selected schedule and modeled resources for each active fabric.

    Validation requires complete assignments, the same rank geometry, the
    selected candidate's exact operations and output slots, and current rates
    consistent with the recorded per-fabric durations.
    """
    if (
        not isinstance(selection, VariantPortfolioSelection)
        or selection.status != "optimal"
        or selection.uncovered_variants
    ):
        raise ValueError("variant validation requires a complete portfolio selection")
    _integer(selection.max_plans, "max_plans", 1)
    ordered = _ordered_profiles(profiles)
    work = _Budget(max_work_items)
    work.use(
        len(selection.candidates) + len(selection.assignments) + len(selection.selected)
    )
    sources = {}
    for entry in selection.candidates:
        if not isinstance(entry, VariantPortfolioCandidate) or entry.name in sources:
            raise ValueError("portfolio candidate names must be unique")
        sources[entry.name] = entry.plan
    selected = set(selection.selected)
    if (
        not selected
        or len(selected) > selection.max_plans
        or not selected <= sources.keys()
        or tuple(sorted(selected)) != selection.selected
    ):
        raise ValueError(
            "selected candidates must respect the portfolio residency limit"
        )
    _candidate_plans(
        {name: sources[name] for name in selection.selected},
        ordered[0][1].topology.ranks,
    )
    assignments = selection.assignments
    if any(not isinstance(entry, VariantPortfolioAssignment) for entry in assignments):
        raise ValueError("portfolio requires valid assignment records")
    if tuple(entry.variant for entry in assignments) != tuple(
        name for name, _ in ordered
    ):
        raise ValueError("portfolio must assign each named fabric exactly once")
    if {entry.candidate for entry in assignments} != selected:
        raise ValueError("portfolio assignments must use the selected candidates")
    size = dict(
        count=count, elements_per_chunk=elements_per_chunk, element_bytes=element_bytes
    )
    results = {}
    for entry, (name, profile) in zip(assignments, ordered, strict=True):
        original = _rebind(sources[entry.candidate], profile.topology, work)
        if entry.plan != original:
            raise ValueError(
                f"variant {name!r} assignment differs from its candidate on this fabric"
            )
        _integer(entry.duration_ns, "variant assignment duration", 0)
        try:
            cost = _budgeted_analysis(profile, work).measure(entry.plan, **size)
        except _CostWorkLimit:
            raise
        except (TypeError, ValueError) as error:
            raise ValueError(f"variant {name!r}: {error}") from error
        if cost.duration_ns != entry.duration_ns:
            raise ValueError(
                f"variant {name!r} assignment duration differs from the current estimate"
            )
        results[name] = cost
    return results
