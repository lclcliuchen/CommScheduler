# Licensed under the MIT License.

"""Price candidate schedules for deployment on named fabric variants."""

from collections.abc import Mapping
from dataclasses import dataclass, replace

from .model import Plan
from .performance import (
    DEFAULT_COST_WORK_ITEMS,
    PerformanceProfile,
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


def _quote(name, analysis, plan, size, work):
    work.use(len(plan.rounds) + len(plan.outputs))
    work.use(sum(map(len, plan.rounds)) + sum(map(len, plan.outputs)))
    try:
        cost = analysis.measure(
            replace(plan, topology=analysis.profile.topology), **size
        )
    except _CostWorkLimit:
        raise
    except (ValueError, TypeError) as error:
        return VariantPortfolioQuote(name, None, str(error))
    return VariantPortfolioQuote(name, cost.duration_ns)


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
    if not isinstance(plans, Mapping) or not plans:
        raise ValueError("provide a nonempty mapping of named candidate plans")
    ordered = _ordered_profiles(profiles)
    work = _Budget(max_work_items)
    work.use(len(plans) * len(ordered))
    candidates = _candidate_plans(plans, ordered[0][1].topology.ranks)
    size = dict(
        count=count, elements_per_chunk=elements_per_chunk, element_bytes=element_bytes
    )
    quotes = {name: [] for name, _ in candidates}
    unaligned = {}
    for name, plan in candidates:
        try:
            _width(plan.request, **size)
        except _UnalignedCount as error:
            unaligned[name] = str(error)
    for variant, profile in ordered:
        analysis = _Analysis(profile, max_work_items)
        # Include profile indexing in the same budget as every estimate.
        work.use(analysis.topology_work)
        analysis.budget = work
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
