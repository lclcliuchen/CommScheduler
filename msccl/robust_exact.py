# Licensed under the MIT License.

"""Bounded minimax schedule synthesis for competing fabric timing profiles."""

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from itertools import chain

from . import exact
from .cost_portfolio import _sizes
from .model import CustomRequest, Plan, Request, Topology, _integer
from .performance import (
    DEFAULT_COST_WORK_ITEMS,
    PerformanceProfile,
    _Budget,
    _CostWorkLimit,
    _data_bytes,
    _layout_counts,
    _UnalignedCount,
    _width,
)
from .performance_exact import CostProof, _chunk_options, _pay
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


@dataclass(frozen=True, slots=True)
class VariantLayoutSynthesis:
    status: str
    max_rounds: int
    lower_bound_ns: int | None
    plan: Plan | None
    cost: VariantPlanCost | None
    proofs: tuple[CostProof, ...]
    detail: str | None = None

    @property
    def upper_bound_ns(self) -> int | None:
        return self.cost.worst_duration_ns if self.cost is not None else None


@dataclass(frozen=True, slots=True)
class VariantMessageCost:
    message_bytes: int
    synthesis: VariantLayoutSynthesis


@dataclass(frozen=True, slots=True)
class _PreparedLayout:
    origins: tuple
    horizon: int = 0
    timing_terms: int = 0
    encoding: exact._Encoding | None = None
    flags: tuple = ()
    terminal: VariantCostSynthesis | None = None


@dataclass(slots=True)
class _VariantCostSession:
    common: Topology
    analyses: tuple
    work: _Budget
    deadline: int
    max_rounds: int
    checkpoint: Callable[[], None]
    counts: dict = field(default_factory=dict)
    prepared: dict = field(default_factory=dict)


def _elapsed_objectives(encoding, analyses, width, chunk_bytes, checkpoint):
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
        checkpoint()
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
            checkpoint()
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


def _stopped(status, max_rounds, lower, detail, incumbent):
    plan, cost = incumbent
    return VariantCostSynthesis(status, max_rounds, lower, plan, cost, detail)


def _search_checkpoint(deadline, cancel):
    if cancel is not None and not callable(cancel):
        raise TypeError("variant cost cancellation must be callable")
    cancelled = False

    def checkpoint():
        nonlocal cancelled
        if cancelled or (cancel is not None and cancel()):
            cancelled = True
            raise exact._ExactUnproved(
                "cancelled", "variant cost synthesis was cancelled"
            )
        exact._budget_ms(deadline)

    return checkpoint


def _solve_horizon(
    prepared, problem, analyses, size, width, max_rounds, incumbent, checkpoint
):
    checkpoint()
    encoding, flags, horizon = prepared.encoding, prepared.flags, prepared.horizon
    elapsed = _elapsed_objectives(
        encoding, analyses, width, width * size["element_bytes"], checkpoint
    )
    worst = encoding.z3.Int("worst_fabric_ns", ctx=encoding.context)
    encoding.solver.add(*(worst >= duration for duration in elapsed))
    model = None
    lower = 0
    interrupted = None
    plan, cost = incumbent
    upper = cost.worst_duration_ns if cost is not None else None
    try:
        if upper is None:
            checkpoint()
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
            checkpoint()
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
            return _stopped(error.reason, max_rounds, lower, str(error), incumbent)
        interrupted = error

    if model is not None:
        plan = encoding.materialize(*problem, model, horizon)
        plan = replace(plan, rounds=tuple(step for step in plan.rounds if step))
        try:
            cost = _price_across(plan, analyses, **size)
        except _CostWorkLimit as error:
            return _stopped("work-limit", max_rounds, lower, str(error), incumbent)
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


def _compile_layout(request, session):
    common, deadline = session.common, session.deadline
    max_rounds, analyses = session.max_rounds, session.analyses
    origins = exact._output_origins(common, request)
    goals = exact._remote_goals(origins)
    if not goals:
        return _PreparedLayout(origins)
    if any(len(payload) > 1 for payload in goals):
        for name, analysis in analyses:
            if analysis.profile.reduction is None:
                raise ValueError(
                    f"variant {name!r} requires a reduction performance profile"
                )
    session.checkpoint()
    try:
        path, _, cut = exact._bounds_for_search(common, goals, origins, deadline)
    except exact._UnreachableOutput as error:
        return _PreparedLayout(
            origins,
            terminal=VariantCostSynthesis(
                "unreachable", max_rounds, None, detail=str(error)
            ),
        )
    required = max(path, cut.rounds if cut is not None else 0)
    if required > max_rounds:
        return _PreparedLayout(
            origins,
            terminal=VariantCostSynthesis(
                "infeasible",
                max_rounds,
                None,
                detail=f"common constraints require at least {required} rounds",
            ),
        )
    payloads, terms = exact._payloads_and_terms(common, goals, deadline=deadline)
    horizon = min(max_rounds, exact._publication_limit(common, payloads))
    timing_terms = horizon * sum(
        len(analysis.links)
        + common.ranks
        + 1
        + sum(len(group.links) for group in analysis.profile.topology.capacity_groups)
        for _, analysis in analyses
    )
    graph_terms = horizon * terms
    if graph_terms + timing_terms > exact._MAX_MODEL_TERMS:
        raise exact._ExactUnproved(
            "model-limit", "variant cost model exceeds its term budget"
        )
    session.work.use(graph_terms)
    session.checkpoint()
    encoding = exact._Encoding(common, goals, payloads, deadline)
    return _PreparedLayout(
        origins, horizon, timing_terms, encoding, tuple(encoding._goals_at(horizon))
    )


def _solve_layout(request, session, size, initial=None):
    width = _width(request, **size)
    common, analyses, max_rounds = session.common, session.analyses, session.max_rounds
    key = request.chunks if isinstance(request, Request) else None
    incumbent = (None, None)
    try:
        if initial is not None:
            if not isinstance(initial, Plan) or initial.request != request:
                raise ValueError(
                    "initial plan must implement the requested chunk layout"
                )
            if len(initial.rounds) > max_rounds:
                raise ValueError("initial plan exceeds the round horizon")
            plan = replace(initial, topology=common)
            incumbent = plan, _price_across(plan, analyses, **size)
        session.checkpoint()
        if key not in session.counts:
            session.counts[key] = _layout_counts(request, common.ranks, session.work)
        inputs, outputs = session.counts[key]
        session.work.use(common.ranks)
        _data_bytes(inputs, outputs, width * size["element_bytes"])
        if key not in session.prepared:
            session.prepared[key] = _compile_layout(request, session)
        prepared = session.prepared[key]
        if prepared.terminal is not None:
            return prepared.terminal
        if prepared.encoding is None:
            plan = exact._local_plan(common, request, prepared.origins)
            cost = _price_across(plan, analyses, **size)
            return VariantCostSynthesis("optimal", max_rounds, 0, plan, cost)
        session.work.use(prepared.timing_terms)
        solver = prepared.encoding.solver
        solver.push()
        try:
            return _solve_horizon(
                prepared,
                (common, request, prepared.origins),
                analyses,
                size,
                width,
                max_rounds,
                incumbent,
                session.checkpoint,
            )
        finally:
            solver.pop()
    except exact._ExactUnproved as error:
        return _stopped(error.reason, max_rounds, 0, str(error), incumbent)
    except _CostWorkLimit as error:
        return _stopped("work-limit", max_rounds, 0, str(error), incumbent)


def _common_profiles(request, profiles, max_work_items):
    analyses = _profile_analyses(profiles, max_work_items)
    common = _intersect(
        tuple((name, analysis.profile.topology) for name, analysis in analyses)
    )
    request.check_ranks(common.ranks)
    return common, analyses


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
    initial_plan: Plan | None = None,
    cancel: Callable[[], bool] | None = None,
) -> VariantCostSynthesis:
    """Minimize the worst total modeled duration of one common schedule.

    An optional initial plan is checked on each fabric and supplies an
    upper bound, including when search stops before proving a minimum.
    The cancellation callback is polled between bounded search operations.
    """
    if not isinstance(request, (Request, CustomRequest)):
        raise ValueError("variant cost synthesis requires a collective request")
    _integer(max_rounds, "max_rounds", 0)
    deadline = exact._exact_deadline(timeout_ms)
    checkpoint = _search_checkpoint(deadline, cancel)
    size = dict(
        count=count, elements_per_chunk=elements_per_chunk, element_bytes=element_bytes
    )
    _width(request, **size)
    try:
        common, analyses = _common_profiles(request, profiles, max_work_items)
    except _CostWorkLimit as error:
        return _stopped("work-limit", max_rounds, 0, str(error), (None, None))
    session = _VariantCostSession(
        common, analyses, _Budget(max_work_items), deadline, max_rounds, checkpoint
    )
    return _solve_layout(request, session, size, initial_plan)


def synthesize_variant_layouts_by_cost(
    request: Request | CustomRequest,
    profiles: Mapping[str, PerformanceProfile],
    *,
    max_rounds: int,
    timeout_ms: int,
    count: int | None = None,
    elements_per_chunk: int | None = None,
    element_bytes: int,
    chunk_counts: Iterable[int] | None = None,
    max_work_items: int = DEFAULT_COST_WORK_ITEMS,
    cancel: Callable[[], bool] | None = None,
) -> VariantLayoutSynthesis:
    """Compare aligned layouts of the same collective under one search budget.

    Each layout contributes its lower bound even when its search stops early.
    A finite common optimum is reported only when a priced witness meets the
    lowest bound among all layouts still eligible to win. Ties choose the
    smaller chunk count.
    The cancellation callback stops work across all remaining layouts.
    """
    if not isinstance(request, (Request, CustomRequest)):
        raise ValueError("variant layout synthesis requires a collective request")
    _integer(max_rounds, "max_rounds", 0)
    deadline = exact._exact_deadline(timeout_ms)
    checkpoint = _search_checkpoint(deadline, cancel)
    work = _Budget(max_work_items)
    size = dict(
        count=count, elements_per_chunk=elements_per_chunk, element_bytes=element_bytes
    )
    try:
        options = _chunk_options(request, chunk_counts, work)
        common, analyses = _common_profiles(request, profiles, max_work_items)
    except _CostWorkLimit as error:
        return VariantLayoutSynthesis(
            "incomplete", max_rounds, 0, None, None, (), str(error)
        )

    session = _VariantCostSession(
        common, analyses, work, deadline, max_rounds, checkpoint
    )
    return _solve_layouts(request, session, options, size)


def _solve_layouts(request, session, options, size):
    proofs = []
    plan = cost = None
    for chunks in options:
        layout = request if chunks is None else replace(request, chunks=chunks)
        try:
            result = _solve_layout(layout, session, size)
        except _UnalignedCount as error:
            proofs.append(CostProof(chunks, "unaligned", detail=str(error)))
            continue
        proofs.append(
            CostProof(
                chunks,
                result.status,
                result.lower_bound_ns,
                result.upper_bound_ns,
                result.detail,
            )
        )
        if result.cost is not None and (
            cost is None or result.upper_bound_ns < cost.worst_duration_ns
        ):
            plan, cost = result.plan, result.cost

    lower = min(
        (proof.lower_bound_ns for proof in proofs if proof.lower_bound_ns is not None),
        default=None,
    )
    if cost is not None and lower == cost.worst_duration_ns:
        status = "optimal"
    elif lower is not None:
        status = "incomplete"
    elif all(proof.status == "unaligned" for proof in proofs):
        status = "unaligned"
    else:
        status = "infeasible"
    return VariantLayoutSynthesis(
        status, session.max_rounds, lower, plan, cost, tuple(proofs)
    )


def synthesize_variant_message_costs(
    request: Request | CustomRequest,
    profiles: Mapping[str, PerformanceProfile],
    *,
    message_bytes: Iterable[int],
    element_bytes: int,
    max_rounds: int,
    timeout_ms: int,
    chunk_counts: Iterable[int] | None = None,
    max_work_items: int = DEFAULT_COST_WORK_ITEMS,
    cancel: Callable[[], bool] | None = None,
) -> tuple[VariantMessageCost, ...]:
    """Prove worst-fabric cost across a finite set of exact message sizes.

    Sizes measure the largest per-rank input or output buffer. Capacity and
    origin constraints for each chunk layout are reused across sizes, with
    size-dependent timing constraints scoped to each search. Every size shares
    the deadline and each profile's verification budget.
    """
    if not isinstance(request, (Request, CustomRequest)):
        raise ValueError("variant size synthesis requires a collective request")
    _integer(max_rounds, "max_rounds", 0)
    deadline = exact._exact_deadline(timeout_ms)
    checkpoint = _search_checkpoint(deadline, cancel)
    work = _Budget(max_work_items)
    options = _chunk_options(request, chunk_counts, work)
    common, analyses = _common_profiles(request, profiles, max_work_items)
    sizes = _sizes(message_bytes, element_bytes, request, common.ranks)
    work.use(len(sizes) * len(options))
    session = _VariantCostSession(
        common, analyses, work, deadline, max_rounds, checkpoint
    )
    return tuple(
        VariantMessageCost(message, _solve_layouts(request, session, options, size))
        for message, size in sizes.items()
    )
