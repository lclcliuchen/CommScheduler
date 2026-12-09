# Licensed under the MIT License.

"""Capacity-checked repetition of a collective at a fixed launch interval."""

from collections import Counter
from dataclasses import dataclass

from . import exact
from .authoring_exact import _charge_model, _earliest, _Encoding
from .bounds import _Work, _WorkLimit
from .io import _array, _record, plan_document, read_plan
from .model import Plan, Transfer, _integer
from .workload import (
    DEFAULT_WORKLOAD_WORK_ITEMS,
    WorkloadJob,
    WorkloadSchedule,
    _namespace,
    _placements,
)
from .workload_exact import _constraints, _resource_floor

PERIODIC_PLAN_FORMAT = "commscheduler.periodic-plan/v2"


class PipelinePlanningError(ValueError):
    """Periodic search could not establish a minimum under its bounds."""

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class PeriodicPlan:
    """A source Plan and operation offsets relative to each launch."""

    plan: Plan
    interval: int
    positions: tuple[int, ...]
    preserve_rounds: bool = False
    max_reductions_per_rank: int | None = None
    routing: str = "fixed"

    def __post_init__(self):
        if not isinstance(self.plan, Plan):
            raise TypeError("a periodic plan requires a source Plan")
        _integer(self.interval, "pipeline launch interval", 1)
        if not isinstance(self.positions, tuple):
            raise TypeError("pipeline positions must be a tuple")
        if type(self.preserve_rounds) is not bool:
            raise ValueError("preserve_rounds must be a Boolean")
        if self.max_reductions_per_rank is not None:
            _integer(self.max_reductions_per_rank, "max_reductions_per_rank", 1)
        if self.routing not in ("fixed", "joint"):
            raise ValueError("pipeline routing must be fixed or joint")
        if self.routing == "joint" and self.preserve_rounds:
            raise ValueError(
                "joint pipeline routing cannot preserve source round barriers"
            )


@dataclass(frozen=True, slots=True)
class PipelineStats:
    interval: int
    latency: int
    transfers_per_instance: int
    reductions_per_instance: int
    peak_link_load: int
    capacity_group_peaks: tuple[tuple[str, int], ...]
    peak_reductions_per_rank: tuple[int, ...]


def _validate(pipeline, layout, work):
    single, stats = _placements(
        layout, (pipeline.positions,), pipeline.max_reductions_per_rank, work
    )
    topology = pipeline.plan.topology
    links = {(link.source, link.target): link.capacity for link in topology.links}
    by_link = topology.groups_by_link()
    groups = {group.name: group.capacity for group in topology.capacity_groups}
    work.charge(len(links) + len(groups) + sum(map(len, by_link.values())))
    traffic, group_load, local_load = Counter(), Counter(), Counter()
    for step, operations in enumerate(single.plan.rounds):
        phase = step % pipeline.interval
        for operation in operations:
            if isinstance(operation, Transfer):
                edge = operation.source.rank, operation.target.rank
                traffic[phase, edge] += 1
                for group in by_link[edge]:
                    group_load[phase, group.name] += 1
                work.charge(1 + len(by_link[edge]))
            else:
                local_load[phase, operation.target.rank] += 1
                work.charge(1)
    for (phase, edge), load in traffic.items():
        if load > links[edge]:
            raise ValueError(
                f"pipeline phase {phase} exceeds capacity of link {edge[0]}->{edge[1]}"
            )
    peaks = dict.fromkeys(groups, 0)
    for (phase, name), load in group_load.items():
        if load > groups[name]:
            raise ValueError(
                f"pipeline phase {phase} exceeds shared capacity of group {name!r}"
            )
        peaks[name] = max(peaks[name], load)
    local_peaks = [0] * topology.ranks
    for (phase, rank), load in local_load.items():
        cap = pipeline.max_reductions_per_rank
        if cap is not None and load > cap:
            raise ValueError(
                f"pipeline phase {phase} exceeds the reduction limit at rank {rank}"
            )
        local_peaks[rank] = max(local_peaks[rank], load)
    return PipelineStats(
        pipeline.interval,
        stats.schedule.rounds,
        stats.schedule.transfers,
        stats.schedule.reductions,
        max(traffic.values(), default=0),
        tuple(peaks.items()),
        tuple(local_peaks),
    )


def validate_pipeline(
    pipeline: PeriodicPlan, *, max_work_items: int = DEFAULT_WORKLOAD_WORK_ITEMS
) -> PipelineStats:
    """Replay one launch and check the capacity of every occupied periodic phase."""
    if not isinstance(pipeline, PeriodicPlan):
        raise TypeError("pipeline verification requires a PeriodicPlan")
    work = _Work(max_work_items)
    try:
        layout = _namespace(
            (
                WorkloadJob(
                    "instance", pipeline.plan, preserve_rounds=pipeline.preserve_rounds
                ),
            ),
            work,
        )
        return _validate(pipeline, layout, work)
    except _WorkLimit as error:
        raise ValueError("pipeline verification exceeds its work budget") from error


class _PeriodicEncoding(_Encoding):
    def __init__(self, *args, interval, **kwargs):
        self.interval = interval
        super().__init__(*args, **kwargs)

    def _capacity(self, variables, capacity):
        if len(variables) > capacity:
            super()._capacity(
                tuple(value % self.interval for value in variables), capacity
            )


def _schedule(
    layout, maximum_interval, maximum_latency, reduction_limit, work, deadline
):
    graph, releases, latest, users, (order,) = _constraints(
        layout, maximum_latency, reduction_limit, work, deadline
    )
    if not order:
        return 1, ()
    earliest = _earliest(graph, order, releases)
    latency_floor = max(max(earliest.values()) + 1, _resource_floor(users, earliest))
    if latency_floor > maximum_latency or any(
        earliest[index] > latest[index] for index in order
    ):
        raise PipelinePlanningError(
            "infeasible", f"one pipeline instance needs at least {latency_floor} rounds"
        )
    interval_floor = max(
        ((len(ops) + res.capacity - 1) // res.capacity for res, ops in users.items()),
        default=1,
    )
    terms = _charge_model(graph, users)
    # Launching at or beyond the latency bound cannot overlap operations.
    # Testing one such interval covers all larger intervals.
    limit = min(maximum_interval, maximum_latency)
    for interval in range(interval_floor, limit + 1):
        exact._budget_ms(deadline)
        work.charge(terms)
        encoding = _PeriodicEncoding(
            graph, earliest, latest, users, deadline, interval=interval
        )
        witness = encoding.witness(maximum_latency)
        if witness is None:
            continue
        positions = encoding.positions(witness)
        latency = max(positions.values()) + 1
        if latency > latency_floor:
            result = exact._search(encoding, latency_floor, latency)
            if result is None:
                raise RuntimeError("pipeline solver contradicted its own witness")
            _, model = result
            positions = encoding.positions(model)
        return interval, tuple(positions[index] for index in order)
    raise PipelinePlanningError(
        "infeasible",
        f"no pipeline fits within {limit} launch rounds and {maximum_latency} latency rounds",
    )


def compile_pipeline(
    plan: Plan,
    *,
    max_interval: int,
    max_latency: int,
    preserve_rounds: bool = False,
    max_reductions_per_rank: int | None = None,
    timeout_ms: int = exact.DEFAULT_EXACT_TIMEOUT_MS,
    max_work_items: int = DEFAULT_WORKLOAD_WORK_ITEMS,
) -> PeriodicPlan:
    """Prove the shortest launch interval, then latency, for the supplied routes.

    Every launch follows one repeated pattern. At steady state, work at
    offsets with the same residue modulo the interval shares physical capacity.
    """
    _integer(max_interval, "max_interval", 1)
    _integer(max_latency, "max_latency", 0)
    if max_reductions_per_rank is not None:
        _integer(max_reductions_per_rank, "max_reductions_per_rank", 1)
    job = WorkloadJob("instance", plan, preserve_rounds=preserve_rounds)
    deadline = exact._exact_deadline(timeout_ms)
    work = _Work(max_work_items)
    try:
        layout = _namespace((job,), work)
        interval, positions = _schedule(
            layout, max_interval, max_latency, max_reductions_per_rank, work, deadline
        )
        pipeline = PeriodicPlan(
            plan, interval, positions, preserve_rounds, max_reductions_per_rank
        )
        _validate(pipeline, layout, work)
        exact._budget_ms(deadline)
    except _WorkLimit as error:
        raise PipelinePlanningError(
            "work-limit", "pipeline search exceeds its work budget"
        ) from error
    except exact._ExactUnproved as error:
        raise PipelinePlanningError(error.reason, str(error)) from error
    return pipeline


def materialize_pipeline(
    pipeline: PeriodicPlan,
    instances: int,
    *,
    max_work_items: int = DEFAULT_WORKLOAD_WORK_ITEMS,
) -> WorkloadSchedule:
    """Expand finitely many launches into an independently verifiable workload.

    Per-rank input and output rows concatenate launch buffers in time order.
    The resulting Plan can use the normal runtime XML and padding exporters.
    """
    _integer(instances, "pipeline instance count", 1)
    stats = validate_pipeline(pipeline, max_work_items=max_work_items)
    work = _Work(max_work_items)
    try:
        work.charge((instances - 1) * pipeline.interval + stats.latency)
        jobs = (
            WorkloadJob(
                f"instance-{index}",
                pipeline.plan,
                release=index * pipeline.interval,
                preserve_rounds=pipeline.preserve_rounds,
            )
            for index in range(instances)
        )
        layout = _namespace(jobs, work)
        positions = (
            tuple(job.release + position for position in pipeline.positions)
            for job in layout.jobs
        )
        result, _ = _placements(
            layout, positions, pipeline.max_reductions_per_rank, work
        )
    except _WorkLimit as error:
        raise ValueError("pipeline expansion exceeds its work budget") from error
    return result


def pipeline_document(pipeline: PeriodicPlan) -> dict:
    """Serialize the source Plan, launch interval, and verified offsets."""
    document = {
        "format": PERIODIC_PLAN_FORMAT,
        "plan": plan_document(pipeline.plan),
        "interval": pipeline.interval,
        "positions": list(pipeline.positions),
        "preserve_rounds": pipeline.preserve_rounds,
        "max_reductions_per_rank": pipeline.max_reductions_per_rank,
    }
    if pipeline.routing != "fixed":
        document["routing"] = pipeline.routing
    return document


def read_pipeline(
    value, *, max_work_items: int = DEFAULT_WORKLOAD_WORK_ITEMS
) -> PeriodicPlan:
    """Read and verify a periodic schedule before expanding any launches."""
    fields = _record(
        value,
        "periodic plan",
        (
            "format",
            "plan",
            "interval",
            "positions",
            "preserve_rounds",
            "max_reductions_per_rank",
        ),
        ("routing",),
    )
    if fields["format"] != PERIODIC_PLAN_FORMAT:
        raise ValueError(f"expected periodic plan format {PERIODIC_PLAN_FORMAT}")
    pipeline = PeriodicPlan(
        read_plan(fields["plan"]),
        fields["interval"],
        tuple(_array(fields["positions"], "pipeline positions")),
        fields["preserve_rounds"],
        fields["max_reductions_per_rank"],
        fields.get("routing", "fixed"),
    )
    validate_pipeline(pipeline, max_work_items=max_work_items)
    return pipeline
