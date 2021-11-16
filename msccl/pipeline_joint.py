# Licensed under the MIT License.

"""Synthesize collective routes and the phases of a periodic schedule."""

from collections import defaultdict

from . import exact
from .bounds import _request_layout, _Work, _WorkLimit
from .model import CustomRequest, Request, Topology, _integer
from .pipeline import PeriodicPlan, PipelinePlanningError, _validate
from .workload import DEFAULT_WORKLOAD_WORK_ITEMS, WorkloadJob, _namespace


class _PeriodicRouteEncoding(exact._Encoding):
    def __init__(self, *args, interval, **kwargs):
        super().__init__(*args, **kwargs)
        self.interval = interval
        self.phase_loads = {}

    def _accumulate(self, label, index, step, activity, capacity):
        """Maintain one running capacity constraint for each resource phase."""
        if not activity:
            return
        self._remaining_ms()
        z3 = self.z3
        key = label, index, step % self.interval
        earlier = self.phase_loads.get(key, 0)
        used = z3.Int(f"{label}_load_{step}_{index}", ctx=self.context)
        self.solver.add(
            used == earlier + z3.Sum([z3.If(flag, 1, 0) for flag in activity]),
            used <= capacity,
        )
        self.phase_loads[key] = used

    def _append_round(self):
        step = len(self.sends)
        super()._append_round()
        sends = self.sends[-1]
        for index, link in enumerate(self.links):
            self._accumulate("link", index, step, sends[index], link.capacity)
        for index, (capacity, edges) in enumerate(self.groups):
            moves = tuple(move for edge in edges for move in sends[edge])
            self._accumulate("group", index, step, moves, capacity)
        if self.max_reductions_per_rank is not None:
            actions = defaultdict(list)
            for _, rank, action, _ in self.reductions[-1]:
                actions[rank].append(action)
            for rank, reductions in actions.items():
                self._accumulate(
                    "sum", rank, step, reductions, self.max_reductions_per_rank
                )


def _solve(
    topology,
    request,
    maximum_interval,
    maximum_latency,
    reduction_limit,
    work,
    deadline,
):
    request.check_ranks(topology.ranks)
    work.charge(topology.ranks + len(topology.links))
    work.charge(
        sum(request.input_count(topology.ranks, rank) for rank in range(topology.ranks))
    )
    layout = _request_layout(topology, request, work)
    goals = exact._remote_goals(layout)
    if not goals:
        local = exact._local_plan(topology, request, layout)
        return PeriodicPlan(
            local, 1, (), max_reductions_per_rank=reduction_limit, routing="joint"
        )

    path, _, cut = exact._bounds_for_search(topology, goals, layout, deadline)
    cut_floor = 0 if cut is None else cut.rounds
    interval_floor = max(1, cut_floor)
    latency_floor = max(path, cut_floor)
    if latency_floor > maximum_latency or interval_floor > maximum_interval:
        raise PipelinePlanningError(
            "infeasible",
            f"joint pipeline requires at least {interval_floor} launch rounds and {latency_floor} latency rounds",
        )
    payloads, base_terms = exact._payloads_and_terms(topology, goals, deadline=deadline)
    memberships = len(topology.links) + sum(
        len(group.links) for group in topology.capacity_groups
    )
    resources = len(topology.links) + len(topology.capacity_groups)
    terms = base_terms + memberships * len(payloads) + 3 * resources
    if reduction_limit is not None:
        terms += topology.ranks * (3 + sum(len(payload) > 1 for payload in payloads))
    # Beyond the latency bound, launches have no overlapping operations.
    last = min(maximum_interval, maximum_latency)
    for interval in range(interval_floor, last + 1):
        model_limit = min(maximum_latency, exact._MAX_MODEL_TERMS // terms)
        limit = min(model_limit, work.remaining // terms)
        if latency_floor <= limit:
            encoding = _PeriodicRouteEncoding(
                topology,
                goals,
                payloads,
                deadline,
                interval=interval,
                max_reductions_per_rank=reduction_limit,
            )
            result = exact._search(encoding, latency_floor, limit)
            work.charge(terms * len(encoding.sends))
            if result is not None:
                rounds, model = result
                plan = encoding.materialize(topology, request, layout, model, rounds)
                positions = tuple(
                    step
                    for step, operations in enumerate(plan.rounds)
                    for _ in operations
                )
                if max(positions, default=-1) + 1 != rounds:
                    raise RuntimeError(
                        "joint pipeline witness contradicted its proven latency"
                    )
                return PeriodicPlan(
                    plan,
                    interval,
                    positions,
                    max_reductions_per_rank=reduction_limit,
                    routing="joint",
                )
        if limit < maximum_latency:
            reason = "work-limit" if limit < model_limit else "model-limit"
            raise PipelinePlanningError(
                reason,
                f"joint pipeline minimum remains unproved at interval {interval} due to its {reason}",
            )
    raise PipelinePlanningError(
        "infeasible",
        f"no joint pipeline fits within {last} launch rounds and {maximum_latency} latency rounds",
    )


def synthesize_pipeline(
    topology: Topology,
    request: Request | CustomRequest,
    *,
    max_interval: int,
    max_latency: int,
    max_reductions_per_rank: int | None = None,
    timeout_ms: int = exact.DEFAULT_EXACT_TIMEOUT_MS,
    max_work_items: int = DEFAULT_WORKLOAD_WORK_ITEMS,
) -> PeriodicPlan:
    """Prove a minimum launch interval and then latency over legal routes.

    Each instance follows the same data flow and relative round assignments.
    Link, group, and optional local sum capacity apply across all launches.
    Values published during a round become available on the next round.
    """
    if not isinstance(topology, Topology) or not isinstance(
        request, (Request, CustomRequest)
    ):
        raise TypeError(
            "joint pipeline synthesis requires a Topology and a collective request"
        )
    _integer(max_interval, "max_interval", 1)
    _integer(max_latency, "max_latency", 0)
    if max_reductions_per_rank is not None:
        _integer(max_reductions_per_rank, "max_reductions_per_rank", 1)
    deadline = exact._exact_deadline(timeout_ms)
    work = _Work(max_work_items)
    try:
        pipeline = _solve(
            topology,
            request,
            max_interval,
            max_latency,
            max_reductions_per_rank,
            work,
            deadline,
        )
        layout = _namespace((WorkloadJob("instance", pipeline.plan),), work)
        _validate(pipeline, layout, work)
        exact._budget_ms(deadline)
    except _WorkLimit as error:
        raise PipelinePlanningError(
            "work-limit", "joint pipeline synthesis exceeds its work budget"
        ) from error
    except exact._UnreachableOutput as error:
        raise PipelinePlanningError("infeasible", str(error)) from error
    except exact._ExactUnproved as error:
        raise PipelinePlanningError(error.reason, str(error)) from error
    return pipeline
