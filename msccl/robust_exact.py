# Licensed under the MIT License.

"""Bounded minimax schedule synthesis for competing fabric timing profiles."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import chain

from . import exact
from .model import CustomRequest, Plan, Request, _integer
from .performance import (
    DEFAULT_COST_WORK_ITEMS,
    PerformanceProfile,
    _Budget,
    _CostWorkLimit,
    _data_bytes,
    _layout_counts,
    _width,
)
from .performance_exact import _pay
from .robust import VariantPlanCost, _intersect, _price_across, _profile_analyses


@dataclass(frozen=True, slots=True)
class VariantCostSynthesis:
    status: str
    max_rounds: int
    lower_bound_ns: int | None
    plan: Plan | None = None
    cost: VariantPlanCost | None = None
    detail: str | None = None

    @property
    def upper_bound_ns(self) -> int | None:
        return self.cost.worst_duration_ns if self.cost is not None else None


def _elapsed_objectives(encoding, analyses, width, chunk_bytes):
    z3 = encoding.z3

    def count(flags):
        return z3.Sum([z3.If(flag, 1, 0) for flag in flags])

    edges = tuple((link.source, link.target) for link in encoding.links)
    index = {edge: position for position, edge in enumerate(edges)}
    scenario_groups = [
        tuple(
            (
                analysis.groups[group.name],
                tuple(index[edge] for edge in group.links if edge in index),
            )
            for group in analysis.profile.topology.capacity_groups
        )
        for _, analysis in analyses
    ]
    totals = [[] for _ in analyses]
    for step, (sends, reductions) in enumerate(
        zip(encoding.sends, encoding.reductions, strict=True)
    ):
        encoding._remaining_ms()
        link_loads = tuple(count(flags) for flags in sends)
        by_rank = defaultdict(list)
        for _, rank, action, operands in reductions:
            by_rank[rank].append((action, operands))
        additions = tuple(
            count(chain.from_iterable(parts for _, parts in operations))
            - count(action for action, _ in operations)
            for operations in by_rank.values()
        )
        busy = z3.Or(
            *chain(
                chain.from_iterable(sends), (action for _, _, action, _ in reductions)
            )
        )
        for scenario, ((_, analysis), groups) in enumerate(
            zip(analyses, scenario_groups, strict=True)
        ):
            encoding._remaining_ms()
            service = z3.Int(f"fabric_{scenario}_step_{step}_ns", ctx=encoding.context)
            encoding.solver.add(service >= 0, z3.Implies(z3.Not(busy), service == 0))
            for edge, load in zip(edges, link_loads, strict=True):
                rate = analysis.links[edge]
                _pay(
                    encoding,
                    service,
                    load,
                    chunk_bytes,
                    rate.startup_ns,
                    rate.bytes_per_second,
                )
            for rate, members in groups:
                if members:
                    _pay(
                        encoding,
                        service,
                        z3.Sum([link_loads[i] for i in members]),
                        chunk_bytes,
                        rate.startup_ns,
                        rate.bytes_per_second,
                    )
            for load in additions:
                rate = analysis.profile.reduction
                _pay(
                    encoding,
                    service,
                    load,
                    width,
                    rate.startup_ns,
                    rate.additions_per_second,
                )
            totals[scenario].append(
                service + z3.If(busy, analysis.profile.round_overhead_ns, 0)
            )
    return tuple(z3.Sum(rounds) for rounds in totals)


def _solve_horizon(encoding, problem, analyses, size, width, horizon, max_rounds):
    flags = tuple(encoding._goals_at(horizon))
    elapsed = _elapsed_objectives(
        encoding, analyses, width, width * size["element_bytes"]
    )
    worst = encoding.z3.Int("worst_fabric_ns", ctx=encoding.context)
    encoding.solver.add(*(worst >= duration for duration in elapsed))
    model = None
    lower = 0
    interrupted = None
    try:
        model = encoding._query(flags, f"the {horizon}-round common horizon")
        if model is None:
            return VariantCostSynthesis(
                "infeasible",
                max_rounds,
                None,
                detail="no common schedule fits the round horizon",
            )
        upper = model.eval(worst).as_long()
        while lower < upper:
            cap = (lower + upper) // 2
            result = encoding._query(
                (*flags, worst <= cap), f"a {cap} ns worst-fabric cap"
            )
            if result is None:
                lower = cap + 1
            else:
                model = result
                upper = model.eval(worst).as_long()
    except exact._ExactUnproved as error:
        if model is None:
            return VariantCostSynthesis(
                error.reason, max_rounds, lower, detail=str(error)
            )
        interrupted = error

    plan = encoding.materialize(*problem, model, horizon)
    plan = replace(plan, rounds=tuple(step for step in plan.rounds if step))
    try:
        cost = _price_across(plan, analyses, **size)
    except _CostWorkLimit as error:
        return VariantCostSynthesis("work-limit", max_rounds, lower, detail=str(error))
    if not lower <= cost.worst_duration_ns <= upper or (
        interrupted is None and cost.worst_duration_ns != lower
    ):
        raise RuntimeError(
            "shared cost model disagrees with the independent fabric estimates"
        )
    return VariantCostSynthesis(
        "optimal" if interrupted is None else interrupted.reason,
        max_rounds,
        lower,
        plan,
        cost,
        str(interrupted) if interrupted is not None else None,
    )


def synthesize_variant_plan_by_cost(
    request: Request | CustomRequest,
    profiles: Mapping[str, PerformanceProfile],
    *,
    max_rounds: int,
    timeout_ms: int,
    count: int | None = None,
    elements_per_chunk: int | None = None,
    element_bytes: int,
    max_work_items: int = DEFAULT_COST_WORK_ITEMS,
) -> VariantCostSynthesis:
    """Minimize the worst total modeled duration of one common schedule."""
    if not isinstance(request, (Request, CustomRequest)):
        raise ValueError("variant cost synthesis requires a collective request")
    _integer(max_rounds, "max_rounds", 0)
    deadline = exact._exact_deadline(timeout_ms)
    size = dict(
        count=count, elements_per_chunk=elements_per_chunk, element_bytes=element_bytes
    )
    width = _width(request, **size)
    try:
        analyses = _profile_analyses(profiles, max_work_items)
        work = _Budget(max_work_items)
        common = _intersect(
            tuple((name, analysis.profile.topology) for name, analysis in analyses)
        )
        request.check_ranks(common.ranks)
        inputs, outputs = _layout_counts(request, common.ranks, work)
        _data_bytes(inputs, outputs, width * element_bytes)
        layout = exact._output_origins(common, request)
        goals = exact._remote_goals(layout)
        if not goals:
            plan = exact._local_plan(common, request, layout)
            cost = _price_across(plan, analyses, **size)
            return VariantCostSynthesis("optimal", max_rounds, 0, plan, cost)
        if any(len(payload) > 1 for payload in goals):
            for name, analysis in analyses:
                if analysis.profile.reduction is None:
                    raise ValueError(
                        f"variant {name!r} requires a reduction performance profile"
                    )
        path, _, cut = exact._bounds_for_search(common, goals, layout, deadline)
        required = max(path, cut.rounds if cut is not None else 0)
        if required > max_rounds:
            return VariantCostSynthesis(
                "infeasible",
                max_rounds,
                None,
                detail=f"common constraints require at least {required} rounds",
            )
        payloads, terms = exact._payloads_and_terms(common, goals, deadline=deadline)
        horizon = min(max_rounds, exact._publication_limit(common, payloads))
        timing_terms = sum(
            len(analysis.links)
            + common.ranks
            + 1
            + sum(
                len(group.links) for group in analysis.profile.topology.capacity_groups
            )
            for _, analysis in analyses
        )
        model_terms = horizon * (terms + timing_terms)
        if model_terms > exact._MAX_MODEL_TERMS:
            raise exact._ExactUnproved(
                "model-limit", "variant cost model exceeds its term budget"
            )
        work.use(model_terms)
        encoding = exact._Encoding(common, goals, payloads, deadline)
        return _solve_horizon(
            encoding,
            (common, request, layout),
            analyses,
            size,
            width,
            horizon,
            max_rounds,
        )
    except exact._UnreachableOutput as error:
        return VariantCostSynthesis("unreachable", max_rounds, None, detail=str(error))
    except exact._ExactUnproved as error:
        return VariantCostSynthesis(error.reason, max_rounds, 0, detail=str(error))
    except _CostWorkLimit as error:
        return VariantCostSynthesis("work-limit", max_rounds, 0, detail=str(error))
