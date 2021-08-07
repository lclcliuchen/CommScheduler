# Licensed under the MIT License.

"""Synthesize minimum-duration schedules under a bounded performance model."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, replace
from itertools import chain
from math import gcd

from . import exact
from .model import CustomRequest, Plan, Request, _integer
from .performance import (
    _NS_PER_SECOND,
    DEFAULT_COST_WORK_ITEMS,
    PerformanceProfile,
    PlanCost,
    _Analysis,
    _CostWorkLimit,
    _data_bytes,
    _layout_counts,
    _UnalignedCount,
    _width,
)


@dataclass(frozen=True, slots=True)
class CostProof:
    """Proven interval for one eligible chunking, or its stopping condition."""

    chunks: int | None
    status: str
    lower_bound_ns: int | None = None
    upper_bound_ns: int | None = None
    detail: str | None = None


@dataclass(frozen=True, slots=True)
class CostSynthesis:
    """A bounded optimization result and its independently verified witness."""

    status: str
    max_rounds: int
    lower_bound_ns: int | None
    plan: Plan | None
    cost: PlanCost | None
    proofs: tuple[CostProof, ...]


def _pay(encoding, service, load, units, startup, per_second):
    # Integer time >= startup + units*load/rate, with the same ceiling as
    # the independent performance interpreter.
    work = units * _NS_PER_SECOND
    scale = gcd(work, per_second)
    encoding.solver.add(
        encoding.z3.Implies(
            load > 0,
            (service - startup) * (per_second // scale) >= load * (work // scale),
        )
    )


def _timed_objective(encoding, analysis, width, chunk_bytes):
    z3 = encoding.z3

    def count(flags):
        return z3.Sum([z3.If(flag, 1, 0) for flag in flags])

    profile = analysis.profile
    prices = []
    for step, (links, reductions) in enumerate(
        zip(encoding.sends, encoding.reductions, strict=True)
    ):
        encoding._remaining_ms()
        service = z3.Int(f"step_service_ns_{step}", ctx=encoding.context)
        usage = tuple(count(flags) for flags in links)
        for edge, demand in zip(encoding.links, usage, strict=True):
            rate = analysis.links[edge.source, edge.target]
            _pay(
                encoding,
                service,
                demand,
                chunk_bytes,
                rate.startup_ns,
                rate.bytes_per_second,
            )
        for group, (_, edges) in zip(
            profile.topology.capacity_groups, encoding.groups, strict=True
        ):
            rate = analysis.groups[group.name]
            _pay(
                encoding,
                service,
                z3.Sum([usage[i] for i in edges]),
                chunk_bytes,
                rate.startup_ns,
                rate.bytes_per_second,
            )

        by_rank = defaultdict(list)
        for _, rank, action, operands in reductions:
            by_rank[rank].append((action, operands))
        for operations in by_rank.values():
            adds = count(chain.from_iterable(parts for _, parts in operations)) - count(
                action for action, _ in operations
            )
            rate = profile.reduction
            _pay(
                encoding,
                service,
                adds,
                width,
                rate.startup_ns,
                rate.additions_per_second,
            )

        busy = z3.Or(
            *chain(
                chain.from_iterable(links), (action for _, _, action, _ in reductions)
            )
        )
        encoding.solver.add(service >= 0)
        encoding.solver.add(z3.Implies(z3.Not(busy), service == 0))
        prices.append(service + z3.If(busy, profile.round_overhead_ns, 0))
    return z3.Sum(prices)


def _materialize(encoding, problem, model, horizon, analysis, size):
    plan = encoding.materialize(*problem, model, horizon)
    # A synchronous round with no publication carries no dependency.
    plan = replace(plan, rounds=tuple(step for step in plan.rounds if step))
    return plan, analysis.measure(plan, **size)


def _minimize_cost(
    encoding, goals, elapsed, horizon, problem, analysis, size, chunks, checkpoint
):
    lower = 0
    model = None
    upper = None
    error = None
    try:
        checkpoint()
        model = encoding._query(goals, f"the {horizon}-round cost horizon")
        if model is None:
            return (
                CostProof(
                    chunks, "infeasible", detail="no schedule fits the round horizon"
                ),
                None,
                None,
            )
        upper = model.eval(elapsed).as_long()
        while lower < upper:
            checkpoint()
            probe = (lower + upper) // 2
            candidate = encoding._query(
                (*goals, elapsed <= probe), f"a {probe} ns cost cap"
            )
            if candidate is None:
                lower = probe + 1
            else:
                model = candidate
                upper = model.eval(elapsed).as_long()
    except exact._ExactUnproved as interrupted:
        if model is None:
            return (
                CostProof(chunks, interrupted.reason, lower, detail=str(interrupted)),
                None,
                None,
            )
        error = interrupted

    try:
        plan, cost = _materialize(encoding, problem, model, horizon, analysis, size)
    except _CostWorkLimit as exhausted:
        return CostProof(chunks, "work-limit", lower, detail=str(exhausted)), None, None
    if not lower <= cost.duration_ns <= upper or (
        error is None and cost.duration_ns != lower
    ):
        raise RuntimeError(
            "cost synthesis disagrees with the independent schedule estimate"
        )
    proof = CostProof(
        chunks,
        "optimal" if error is None else error.reason,
        lower,
        cost.duration_ns,
        str(error) if error else None,
    )
    return proof, plan, cost


@dataclass(slots=True)
class _Prepared:
    layout: tuple
    horizon: int = 0
    timing_terms: int = 0
    encoding: exact._Encoding | None = None
    flags: tuple = ()
    terminal: CostProof | None = None


def _prepare_partition(request, analysis, max_rounds, deadline, chunks):
    topology = analysis.profile.topology
    layout = exact._output_origins(topology, request)
    goals = exact._remote_goals(layout)
    if not goals:
        return _Prepared(layout)
    if (
        any(len(payload) > 1 for payload in goals)
        and analysis.profile.reduction is None
    ):
        raise ValueError(
            "collectives with reductions require a reduction performance profile"
        )
    try:
        path, _, cut = exact._bounds_for_search(topology, goals, layout, deadline)
    except exact._UnreachableOutput as error:
        return _Prepared(
            layout, terminal=CostProof(chunks, "unreachable", detail=str(error))
        )
    lower_rounds = max(path, cut.rounds if cut is not None else 0)
    if lower_rounds > max_rounds:
        return _Prepared(
            layout,
            terminal=CostProof(
                chunks,
                "infeasible",
                detail=f"paths and capacities require at least {lower_rounds} rounds",
            ),
        )
    payloads, terms = exact._payloads_and_terms(topology, goals, deadline=deadline)
    horizon = min(max_rounds, exact._publication_limit(topology, payloads))
    timing_terms = (
        terms + len(analysis.links) + len(analysis.groups) + topology.ranks + 1
    )
    if horizon * (terms + timing_terms) > exact._MAX_MODEL_TERMS:
        raise exact._ExactUnproved(
            "model-limit",
            "cost model exceeds its term budget for the requested round horizon",
        )
    analysis.budget.use(horizon * terms)
    encoding = exact._Encoding(topology, goals, payloads, deadline)
    return _Prepared(
        layout,
        horizon,
        horizon * timing_terms,
        encoding,
        tuple(encoding._goals_at(horizon)),
    )


class _CostSession:
    """Share size-independent provenance and capacity constraints across calls."""

    def __init__(
        self,
        request,
        profile,
        max_rounds,
        timeout_ms,
        chunk_counts,
        max_work_items,
        cancel=None,
    ):
        if not isinstance(request, (Request, CustomRequest)):
            raise TypeError("cost synthesis requires a collective request")
        _integer(max_rounds, "max_rounds", 0)
        if cancel is not None and not callable(cancel):
            raise TypeError("cost cancellation must be callable")
        self.deadline = exact._exact_deadline(timeout_ms)
        self.analysis = _Analysis(profile, max_work_items)
        request.check_ranks(profile.topology.ranks)
        self.request = request
        self.max_rounds = max_rounds
        self.cancel = cancel
        self.options = _chunk_options(request, chunk_counts, self.analysis.budget)
        self.counts = {}
        self.prepared = {}

    def checkpoint(self):
        if self.cancel is not None and self.cancel():
            raise exact._ExactUnproved("cancelled", "cost synthesis was cancelled")
        exact._budget_ms(self.deadline)

    def _solve_variant(self, variant, chunks, size):
        width = _width(variant, **size)
        topology = self.analysis.profile.topology
        chunk_bytes = width * size["element_bytes"]
        self.checkpoint()
        if chunks not in self.counts:
            self.counts[chunks] = _layout_counts(
                variant, topology.ranks, self.analysis.budget
            )
        inputs, outputs = self.counts[chunks]
        _data_bytes(inputs, outputs, chunk_bytes)
        if chunks not in self.prepared:
            self.prepared[chunks] = _prepare_partition(
                variant, self.analysis, self.max_rounds, self.deadline, chunks
            )
        former = self.prepared[chunks]
        if former.terminal is not None:
            return former.terminal, None, None
        if former.encoding is None:
            plan = exact._local_plan(topology, variant, former.layout)
            cost = self.analysis.measure(plan, **size)
            return CostProof(chunks, "optimal", 0, 0), plan, cost
        self.analysis.budget.use(former.timing_terms)
        encoding = former.encoding
        # Only byte-dependent constraints are scoped to the current size.
        encoding.solver.push()
        try:
            elapsed = _timed_objective(encoding, self.analysis, width, chunk_bytes)
            return _minimize_cost(
                encoding,
                former.flags,
                elapsed,
                former.horizon,
                (topology, variant, former.layout),
                self.analysis,
                size,
                chunks,
                self.checkpoint,
            )
        finally:
            encoding.solver.pop()

    def solve(self, *, count, elements_per_chunk, element_bytes, allow_unaligned=False):
        size = {
            "count": count,
            "elements_per_chunk": elements_per_chunk,
            "element_bytes": element_bytes,
        }
        proofs = []
        best_plan = best_cost = None
        for chunks in self.options:
            variant = (
                self.request if chunks is None else replace(self.request, chunks=chunks)
            )
            try:
                proof, plan, cost = self._solve_variant(variant, chunks, size)
            except _UnalignedCount as error:
                proofs.append(CostProof(chunks, "unaligned", detail=str(error)))
            except exact._ExactUnproved as error:
                proofs.append(CostProof(chunks, error.reason, 0, detail=str(error)))
            except _CostWorkLimit as error:
                proofs.append(CostProof(chunks, "work-limit", 0, detail=str(error)))
            else:
                proofs.append(proof)
                if cost is not None and (
                    best_cost is None or cost.duration_ns < best_cost.duration_ns
                ):
                    best_plan, best_cost = plan, cost

        if all(proof.status == "unaligned" for proof in proofs):
            if not allow_unaligned:
                raise ValueError("no requested chunk count divides the call count")
            return CostSynthesis(
                "unaligned", self.max_rounds, None, None, None, tuple(proofs)
            )
        lower = min(
            (
                proof.lower_bound_ns
                for proof in proofs
                if proof.lower_bound_ns is not None
            ),
            default=None,
        )
        if best_cost is not None and best_cost.duration_ns == lower:
            status = "optimal"
        else:
            status = "incomplete" if lower is not None else "infeasible"
        return CostSynthesis(
            status, self.max_rounds, lower, best_plan, best_cost, tuple(proofs)
        )


def _chunk_options(request, chunk_counts, budget):
    if isinstance(request, CustomRequest):
        if chunk_counts is not None:
            raise ValueError(
                "custom cost synthesis uses the request's declared chunk layout"
            )
        return (None,)
    if chunk_counts is None:
        return (request.chunks,)
    unique = set()
    for chunks in chunk_counts:
        budget.use(1)
        _integer(chunks, "chunk count", 1)
        unique.add(chunks)
    if not unique:
        raise ValueError("cost synthesis requires at least one chunk count")
    return tuple(sorted(unique))


def synthesize_plan_by_cost(
    request: Request | CustomRequest,
    profile: PerformanceProfile,
    *,
    max_rounds: int,
    timeout_ms: int,
    count: int | None = None,
    elements_per_chunk: int | None = None,
    element_bytes: int,
    chunk_counts: Iterable[int] | None = None,
    max_work_items: int = DEFAULT_COST_WORK_ITEMS,
) -> CostSynthesis:
    """Search aligned chunkings and prove minimum modeled time within a cap."""
    session = _CostSession(
        request, profile, max_rounds, timeout_ms, chunk_counts, max_work_items
    )
    return session.solve(
        count=count, elements_per_chunk=elements_per_chunk, element_bytes=element_bytes
    )
