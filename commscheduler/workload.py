# Licensed under the MIT License.

"""Isolate and verify independent collectives in a shared round schedule."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import islice

from .bounds import _Work, _WorkLimit
from .check import PlanStats, validate
from .io import _array, _read_request, _record, plan_document, read_plan, read_topology
from .model import CustomRequest, Plan, Reduce, Slot, Topology, Transfer, _integer
from .planner import compile_plan
from .provenance import output_count, output_rows

WORKLOAD_FORMAT = "commscheduler.workload/v2"
WORKLOAD_SCHEDULE_FORMAT = "commscheduler.workload-schedule/v2"
DEFAULT_WORKLOAD_WORK_ITEMS = 250_000


def _job_window(name, release, deadline):
    if not isinstance(name, str) or not name or name.strip() != name:
        raise ValueError(
            "workload job names must be nonempty text without surrounding whitespace"
        )
    _integer(release, "job release", 0)
    if deadline is not None:
        _integer(deadline, "job deadline", release)


@dataclass(frozen=True, slots=True)
class WorkloadJob:
    """A verified-plan job with a release round and optional finish boundary."""

    name: str
    plan: Plan
    release: int = 0
    deadline: int | None = None
    preserve_rounds: bool = False

    def __post_init__(self):
        _job_window(self.name, self.release, self.deadline)
        if not isinstance(self.plan, Plan):
            raise TypeError("a workload job requires a Plan")
        if type(self.preserve_rounds) is not bool:
            raise ValueError("preserve_rounds must be a Boolean")


@dataclass(frozen=True, slots=True)
class WorkloadReservation:
    """A fixed job with an absolute physical round for every operation."""

    job: WorkloadJob
    placements: tuple[int, ...]

    def __post_init__(self):
        if not isinstance(self.job, WorkloadJob):
            raise TypeError("a workload reservation requires a WorkloadJob")
        if not isinstance(self.placements, tuple):
            raise TypeError("reserved workload placements must be a tuple")


@dataclass(frozen=True, slots=True)
class WorkloadSchedule:
    """A combined Plan and a physical round for every operation of every job."""

    jobs: tuple[WorkloadJob, ...]
    placements: tuple[tuple[int, ...], ...]
    plan: Plan
    max_reductions_per_rank: int | None = None
    routing: str = "fixed"
    reserved_jobs: tuple[str, ...] = ()

    def __post_init__(self):
        if self.routing not in ("fixed", "joint"):
            raise ValueError("workload routing must be fixed or joint")
        if self.reserved_jobs and self.routing != "joint":
            raise ValueError("only joint workload routing records reserved jobs")
        if self.routing == "joint":
            names = {job.name for job in self.jobs}
            if any(
                not isinstance(name, str) or name not in names
                for name in self.reserved_jobs
            ):
                raise ValueError("a workload reservation names an unknown job")
            reserved = set(self.reserved_jobs)
            if len(reserved) != len(self.reserved_jobs):
                raise ValueError("a workload reservation names a job more than once")
            if any(
                job.preserve_rounds and job.name not in reserved for job in self.jobs
            ):
                raise ValueError(
                    "joint workload routing cannot preserve source rounds of an unreserved job"
                )


@dataclass(frozen=True, slots=True)
class WorkloadJobStats:
    name: str
    start: int
    finish: int
    operations: int


@dataclass(frozen=True, slots=True)
class WorkloadStats:
    jobs: tuple[WorkloadJobStats, ...]
    schedule: PlanStats
    peak_reductions_per_rank: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _Layout:
    topology: Topology
    jobs: tuple[WorkloadJob, ...]
    operations: tuple[tuple[tuple[Transfer | Reduce, ...], ...], ...]
    request: CustomRequest
    outputs: tuple[tuple[int, ...], ...]


def _sources(operation):
    return (operation.source,) if isinstance(operation, Transfer) else operation.sources


def _namespace(jobs, work):
    collected = []
    names = set()
    for job in jobs:
        work.charge(1)
        if not isinstance(job, WorkloadJob):
            raise TypeError("workloads require WorkloadJob records")
        if job.name in names:
            raise ValueError(f"duplicate workload job {job.name!r}")
        if collected and job.plan.topology != collected[0].plan.topology:
            raise ValueError(f"workload job {job.name!r} uses a different topology")
        collected.append(job)
        names.add(job.name)
    if not collected:
        raise ValueError("workload requires at least one job")
    topology = collected[0].plan.topology
    ranks = topology.ranks
    work.charge(len(collected) * ranks)
    job_inputs = [
        tuple(job.plan.request.input_count(ranks, rank) for rank in range(ranks))
        for job in collected
    ]
    input_counts = tuple(map(sum, zip(*job_inputs, strict=True)))
    work.charge(sum(input_counts))
    next_slots = list(input_counts)
    offsets = [0] * ranks
    outputs = [[] for _ in range(ranks)]
    origins = [[] for _ in range(ranks)]
    operations = []
    for job, inputs in zip(collected, job_inputs, strict=True):
        source = job.plan
        total_inputs = sum(inputs)
        work.charge(len(source.rounds) + sum(map(len, source.outputs)))
        # The standalone validator propagates a provenance counter for each
        # reduction. Charge for those counters before replaying user plans.
        for step in source.rounds:
            for operation in step:
                size = len(_sources(operation))
                work.charge(
                    size + 1
                    if isinstance(operation, Transfer)
                    else total_inputs * size + 1
                )
        validate(source)
        slots = {
            Slot(rank, index): Slot(rank, offsets[rank] + index)
            for rank, count in enumerate(inputs)
            for index in range(count)
        }
        stages = []
        for step in source.rounds:
            renamed = []
            for operation in step:
                rank = operation.target.rank
                target = Slot(rank, next_slots[rank])
                next_slots[rank] += 1
                if isinstance(operation, Transfer):
                    renamed.append(Transfer(slots[operation.source], target))
                else:
                    renamed.append(
                        Reduce(tuple(slots[slot] for slot in operation.sources), target)
                    )
                slots[operation.target] = target
            stages.append(tuple(renamed))
        operations.append(tuple(stages))
        for rank, row in enumerate(output_rows(topology, source.request)):
            for requested in row:
                work.charge(len(requested))
                origins[rank].append(tuple(slots[slot] for slot in requested))
            outputs[rank].extend(
                slots[Slot(rank, index)].index for index in source.outputs[rank]
            )
            offsets[rank] += inputs[rank]
    return _Layout(
        topology,
        tuple(collected),
        tuple(operations),
        CustomRequest(input_counts, tuple(map(tuple, origins))),
        tuple(map(tuple, outputs)),
    )


def _placements(layout, placements, max_reductions_per_rank, work):
    if max_reductions_per_rank is not None:
        _integer(max_reductions_per_rank, "max_reductions_per_rank", 1)
    assigned = []
    job_stats = []
    by_round = {}
    for job, operations, positions in zip(
        layout.jobs, layout.operations, placements, strict=True
    ):
        expected = sum(map(len, operations))
        positions = tuple(islice(positions, expected + 1))
        if len(positions) != expected:
            raise ValueError(
                f"workload job {job.name!r} has the wrong number of placements"
            )
        work.charge(expected)
        for position in positions:
            _integer(position, f"round for workload job {job.name!r}", 0)
            if position < job.release:
                raise ValueError(f"workload job {job.name!r} runs before its release")
            if job.deadline is not None and position >= job.deadline:
                raise ValueError(f"workload job {job.name!r} misses its deadline")
        previous = -1
        cursor = 0
        for step in operations:
            if not step:
                continue
            rounds = positions[cursor : cursor + len(step)]
            if job.preserve_rounds and min(rounds) <= previous:
                raise ValueError(
                    f"workload job {job.name!r} crosses its source round barrier"
                )
            previous = max(rounds)
            for position, op in zip(rounds, step, strict=True):
                by_round.setdefault(position, []).append(op)
            cursor += len(step)
        start = min(positions, default=job.release)
        finish = max(positions) + 1 if positions else job.release
        job_stats.append(WorkloadJobStats(job.name, start, finish, expected))
        assigned.append(positions)

    horizon = max(job.finish for job in job_stats)
    ranks = layout.topology.ranks
    work.charge(horizon + ranks)
    local_peaks = [0] * ranks
    for round_index, operations in sorted(by_round.items()):
        local = Counter(op.target.rank for op in operations if isinstance(op, Reduce))
        for rank, count in local.items():
            if max_reductions_per_rank is not None and count > max_reductions_per_rank:
                raise ValueError(
                    f"workload round {round_index} exceeds the reduction limit at rank {rank}"
                )
            local_peaks[rank] = max(local_peaks[rank], count)
    plan = Plan(
        layout.topology,
        layout.request,
        tuple(tuple(by_round.get(index, ())) for index in range(horizon)),
        layout.outputs,
    )
    stats = WorkloadStats(tuple(job_stats), validate(plan), tuple(local_peaks))
    return WorkloadSchedule(
        layout.jobs, tuple(assigned), plan, max_reductions_per_rank
    ), stats


def place_workload(
    jobs: Iterable[WorkloadJob],
    placements: Iterable[Iterable[int]],
    *,
    max_reductions_per_rank: int | None = None,
    max_work_items: int = DEFAULT_WORKLOAD_WORK_ITEMS,
) -> WorkloadSchedule:
    """Combine isolated job buffers and independently check explicit placements."""
    work = _Work(max_work_items)
    try:
        layout = _namespace(jobs, work)
        result, _ = _placements(layout, placements, max_reductions_per_rank, work)
    except _WorkLimit as error:
        raise ValueError("workload verification exceeds its work budget") from error
    return result


def validate_workload(
    schedule: WorkloadSchedule,
    *,
    max_work_items: int = DEFAULT_WORKLOAD_WORK_ITEMS,
) -> WorkloadStats:
    """Rebuild a workload witness and verify that it describes the saved Plan."""
    work = _Work(max_work_items)
    try:
        layout = _namespace(schedule.jobs, work)
        rebuilt, stats = _placements(
            layout, schedule.placements, schedule.max_reductions_per_rank, work
        )
    except _WorkLimit as error:
        raise ValueError("workload verification exceeds its work budget") from error
    if rebuilt.plan != schedule.plan:
        raise ValueError(
            "combined workload Plan differs from its verified job placements"
        )
    return stats


def _manifest(document):
    fields = _record(document, "workload", ("format", "topology", "jobs"))
    if fields["format"] != WORKLOAD_FORMAT:
        raise ValueError(f"expected workload format {WORKLOAD_FORMAT}")
    return read_topology(fields["topology"]), _array(fields["jobs"], "workload jobs")


def _read_job(value):
    job = _record(
        value,
        "workload job",
        ("name",),
        ("request", "plan", "release", "deadline", "preserve_rounds", "placements"),
    )
    if ("request" in job) == ("plan" in job):
        raise ValueError("a workload job supplies exactly one request or plan")
    return job


def read_workload_jobs(
    document, *, max_work_items: int = DEFAULT_WORKLOAD_WORK_ITEMS
) -> tuple[WorkloadJob, ...]:
    """Read independently routed collective requests or existing job Plans."""
    topology, records = _manifest(document)
    ranks = topology.ranks
    jobs = []
    work = _Work(max_work_items)
    try:
        work.charge(ranks + len(topology.links))
        for value in records:
            work.charge(1)
            job = _read_job(value)
            if "placements" in job:
                raise ValueError("reserved workload placements require joint routing")
            if "plan" in job:
                plan = read_plan(job["plan"])
                if plan.topology != topology:
                    raise ValueError(
                        "workload job plan differs from the manifest topology"
                    )
            else:
                request = _read_request(job["request"])
                request.check_ranks(ranks)
                inputs = sum(request.input_count(ranks, rank) for rank in range(ranks))
                work.charge(ranks * (inputs + output_count(request, ranks)))
                plan = compile_plan(topology, request)
            jobs.append(
                WorkloadJob(
                    job["name"],
                    plan,
                    job.get("release", 0),
                    job.get("deadline"),
                    job.get("preserve_rounds", False),
                )
            )
    except _WorkLimit as error:
        raise ValueError("workload manifest exceeds its work budget") from error
    if not jobs:
        raise ValueError("workload requires at least one job")
    return tuple(jobs)


def workload_schedule_document(schedule: WorkloadSchedule) -> dict:
    """Serialize the combined Plan, job contracts, and per-operation rounds."""
    document = {
        "format": WORKLOAD_SCHEDULE_FORMAT,
        "jobs": [
            {
                "name": job.name,
                "plan": plan_document(job.plan),
                "release": job.release,
                "deadline": job.deadline,
                "preserve_rounds": job.preserve_rounds,
                "placements": list(positions),
            }
            for job, positions in zip(schedule.jobs, schedule.placements, strict=True)
        ],
        "plan": plan_document(schedule.plan),
        "max_reductions_per_rank": schedule.max_reductions_per_rank,
    }
    if schedule.routing != "fixed":
        document["routing"] = schedule.routing
    if schedule.reserved_jobs:
        document["reserved_jobs"] = list(schedule.reserved_jobs)
    return document


def read_workload_schedule(
    document, *, max_work_items: int = DEFAULT_WORKLOAD_WORK_ITEMS
) -> WorkloadSchedule:
    """Read a workload witness and verify its placements and combined Plan."""
    fields = _record(
        document,
        "workload schedule",
        ("format", "jobs", "plan", "max_reductions_per_rank"),
        ("routing", "reserved_jobs"),
    )
    if fields["format"] != WORKLOAD_SCHEDULE_FORMAT:
        raise ValueError(
            f"expected workload schedule format {WORKLOAD_SCHEDULE_FORMAT}"
        )
    jobs, positions = [], []
    for value in _array(fields["jobs"], "workload jobs"):
        job = _record(
            value,
            "workload job",
            ("name", "plan", "release", "deadline", "preserve_rounds", "placements"),
        )
        jobs.append(
            WorkloadJob(
                job["name"],
                read_plan(job["plan"]),
                job["release"],
                job["deadline"],
                job["preserve_rounds"],
            )
        )
        positions.append(tuple(_array(job["placements"], "workload placements")))
    schedule = WorkloadSchedule(
        tuple(jobs),
        tuple(positions),
        read_plan(fields["plan"]),
        fields["max_reductions_per_rank"],
        fields.get("routing", "fixed"),
        tuple(_array(fields.get("reserved_jobs", []), "reserved workload jobs")),
    )
    validate_workload(schedule, max_work_items=max_work_items)
    return schedule
