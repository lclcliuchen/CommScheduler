# Licensed under the MIT License.

"""Synthesize routes and placements jointly across independent collectives."""

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, replace

from . import exact
from .bounds import _request_layout, _Work, _WorkLimit
from .io import _array, _read_request, read_plan
from .model import (
    CustomRequest,
    Plan,
    Reduce,
    Request,
    Slot,
    Topology,
    Transfer,
    _integer,
)
from .workload import (
    DEFAULT_WORKLOAD_WORK_ITEMS,
    WorkloadJob,
    WorkloadReservation,
    WorkloadSchedule,
    _job_window,
    _manifest,
    _namespace,
    _placements,
    _read_job,
    _sources,
)
from .workload_exact import WorkloadPlanningError


@dataclass(frozen=True, slots=True)
class WorkloadRequest:
    """An unrouted collective and its inclusive release and exclusive deadline."""

    name: str
    request: Request | CustomRequest
    release: int = 0
    deadline: int | None = None

    def __post_init__(self):
        _job_window(self.name, self.release, self.deadline)
        if not isinstance(self.request, (Request, CustomRequest)):
            raise TypeError("a joint workload job requires a collective request")


def read_joint_workload(
    document, *, max_work_items: int = DEFAULT_WORKLOAD_WORK_ITEMS
) -> tuple[Topology, tuple[WorkloadRequest | WorkloadReservation, ...]]:
    """Read collective requests and fixed reservations for joint synthesis."""
    topology, records = _manifest(document)
    work = _Work(max_work_items)
    jobs = []
    try:
        work.charge(len(records) + topology.ranks + len(topology.links))
        for value in records:
            job = _read_job(value)
            name, release, deadline = (
                job["name"],
                job.get("release", 0),
                job.get("deadline"),
            )
            preserve_rounds = job.get("preserve_rounds", False)
            if "plan" in job:
                if "placements" not in job:
                    raise ValueError(
                        "joint routing requires reserved Plans to supply placements"
                    )
                placements = _array(job["placements"], "reserved workload placements")
                work.charge(len(placements))
                plan = read_plan(job["plan"])
                if plan.topology != topology:
                    raise ValueError(
                        "workload job plan differs from the manifest topology"
                    )
                jobs.append(
                    WorkloadReservation(
                        WorkloadJob(name, plan, release, deadline, preserve_rounds),
                        tuple(placements),
                    )
                )
                continue
            if "placements" in job or preserve_rounds is not False:
                raise ValueError(
                    "joint routing requires unreserved requests without placements or source round barriers"
                )
            request = _read_request(job["request"])
            request.check_ranks(topology.ranks)
            jobs.append(WorkloadRequest(name, request, release, deadline))
    except _WorkLimit as error:
        raise ValueError("workload manifest exceeds its work budget") from error
    if not jobs:
        raise ValueError("workload requires at least one job")
    return topology, tuple(jobs)


@dataclass(frozen=True, slots=True)
class _Problem:
    jobs: tuple[WorkloadRequest, ...]
    request: CustomRequest
    input_slots: dict[Slot, tuple[int, Slot]]
    output_counts: tuple[tuple[int, ...], ...]
    lower: int


def _partition(topology, entries, reduction_limit, work, deadline):
    names, flexible, reserved = {}, [], []
    for entry in entries:
        work.charge(1)
        exact._budget_ms(deadline)
        if isinstance(entry, WorkloadRequest):
            name = entry.name
            flexible.append(entry)
        elif isinstance(entry, WorkloadReservation):
            name = entry.job.name
            if entry.job.plan.topology != topology:
                raise ValueError(f"workload job {name!r} uses a different topology")
            reserved.append(entry)
        else:
            raise TypeError(
                "joint workloads require WorkloadRequest or WorkloadReservation records"
            )
        if name in names:
            raise ValueError(f"duplicate workload job {name!r}")
        names[name] = None
    if not names:
        raise ValueError("workload requires at least one job")
    locked = None
    if reserved:
        layout = _namespace((entry.job for entry in reserved), work)
        locked, _ = _placements(
            layout, (entry.placements for entry in reserved), reduction_limit, work
        )
    return tuple(names), tuple(flexible), locked


def _pack(topology, jobs, work, deadline):
    ranks = topology.ranks
    links = len(topology.links)
    work.charge(
        ranks + links + sum(len(group.links) for group in topology.capacity_groups)
    )
    input_counts = [0] * ranks
    input_slots = {}
    origins = [[] for _ in range(ranks)]
    output_counts = []
    lower = 0
    for index, job in enumerate(jobs):
        exact._budget_ms(deadline)
        work.charge(1)
        request = job.request
        request.check_ranks(ranks)
        counts = tuple(request.input_count(ranks, rank) for rank in range(ranks))
        work.charge(sum(counts))
        rows = _request_layout(topology, request, work)
        goals = exact._remote_goals(rows)
        root_ranks = {slot.rank for goal in goals for slot in goal}
        work.charge(len(root_ranks) * (ranks + links))
        path_lower, _ = exact._round_bounds(topology, goals, deadline=deadline)
        earliest = job.release + path_lower
        if job.deadline is not None and earliest > job.deadline:
            raise WorkloadPlanningError(
                "infeasible", f"workload job {job.name!r} cannot meet its deadline"
            )
        lower = max(lower, earliest)
        for rank, row in enumerate(rows):
            origins[rank].extend(
                tuple(
                    Slot(slot.rank, input_counts[slot.rank] + slot.index)
                    for slot in payload
                )
                for payload in row
            )
        for rank, count in enumerate(counts):
            for lane in range(count):
                input_slots[Slot(rank, input_counts[rank] + lane)] = (
                    index,
                    Slot(rank, lane),
                )
            input_counts[rank] += count
        output_counts.append(tuple(map(len, rows)))
    request = CustomRequest(tuple(input_counts), tuple(map(tuple, origins)))
    return _Problem(jobs, request, input_slots, tuple(output_counts), lower)


class _ReservedEncoding(exact._Encoding):
    """Include fixed transfers and sums when checking shared dynamic capacity."""

    def __init__(self, *args, reserved, **kwargs):
        super().__init__(*args, **kwargs)
        self.reserved = reserved

    def _append_round(self):
        step = len(self.sends)
        super()._append_round()
        if step >= len(self.reserved) or not self.reserved[step]:
            return

        link_load = Counter()
        reduction_load = Counter()
        for operation in self.reserved[step]:
            if isinstance(operation, Transfer):
                link_load[operation.source.rank, operation.target.rank] += 1
            else:
                reduction_load[operation.target.rank] += 1
        occupied = tuple(link_load[link.source, link.target] for link in self.links)
        for link, terms, usage in zip(
            self.links, self.sends[-1], occupied, strict=True
        ):
            if usage:
                self._limit(terms, link.capacity - usage)
        for capacity, edges in self.groups:
            usage = sum(occupied[index] for index in edges)
            if usage:
                self._limit(
                    tuple(move for edge in edges for move in self.sends[-1][edge]),
                    capacity - usage,
                )

        if self.max_reductions_per_rank is not None and reduction_load:
            actions = defaultdict(list)
            for _, rank, action, _ in self.reductions[-1]:
                actions[rank].append(action)
            for rank, usage in reduction_load.items():
                self._limit(actions[rank], self.max_reductions_per_rank - usage)


def _solve(topology, problem, reserved, maximum, reduction_limit, work, deadline):
    layout = problem.request.output_sources
    goals = exact._remote_goals(layout)
    lower = max(problem.lower, len(reserved))
    if lower > maximum:
        raise WorkloadPlanningError(
            "infeasible",
            f"joint workload releases and paths need at least {lower} rounds",
        )
    if not goals:
        return lower, exact._local_plan(topology, problem.request, layout)

    payloads, terms = exact._payloads_and_terms(topology, goals, deadline=deadline)
    if reduction_limit is not None:
        terms += topology.ranks * sum(len(payload) > 1 for payload in payloads)
    if reserved:
        terms *= 2
    requested = min(
        maximum,
        max(len(reserved), max(job.release for job in problem.jobs))
        + exact._publication_limit(topology, payloads),
    )
    model_limit = min(requested, exact._MAX_MODEL_TERMS // terms)
    limit = min(model_limit, work.remaining // terms)
    if lower <= limit:
        windows = tuple(
            (job.release, maximum if job.deadline is None else job.deadline)
            for job in problem.jobs
        )
        encoding = _ReservedEncoding(
            topology,
            goals,
            payloads,
            deadline,
            reserved=reserved,
            windows=tuple(
                windows[problem.input_slots[payload[0]][0]] for payload in payloads
            ),
            max_reductions_per_rank=reduction_limit,
        )
        result = exact._search(encoding, lower, limit)
        work.charge(terms * len(encoding.sends))
        if result is not None:
            rounds, model = result
            return rounds, encoding.materialize(
                topology, problem.request, layout, model, rounds
            )
    if limit < requested:
        reason = "work-limit" if limit < model_limit else "model-limit"
        raise WorkloadPlanningError(
            reason,
            f"joint workload cannot establish a minimum within its {reason} at {limit} rounds",
        )
    raise WorkloadPlanningError(
        "infeasible",
        f"no joint workload schedule satisfies the bounds within {limit} rounds",
    )


def _split(topology, problem, plan, work):
    """Project independently checkable job plans out of a packed witness."""
    ranks = topology.ranks
    work.charge(len(problem.input_slots) + len(problem.jobs) * ranks)
    local = dict(problem.input_slots)
    next_slots = [
        [job.request.input_count(ranks, rank) for rank in range(ranks)]
        for job in problem.jobs
    ]
    steps = [{} for _ in problem.jobs]
    for round_index, operations in enumerate(plan.rounds):
        work.charge(1)
        for operation in operations:
            inputs = tuple(local[slot] for slot in _sources(operation))
            work.charge(1 + len(inputs))
            job_index = inputs[0][0]
            if any(owner != job_index for owner, _ in inputs):
                raise RuntimeError("joint workload solver crossed job namespaces")
            rank = operation.target.rank
            target = Slot(rank, next_slots[job_index][rank])
            next_slots[job_index][rank] += 1
            local[operation.target] = (job_index, target)
            operands = tuple(slot for _, slot in inputs)
            projected = (
                Transfer(operands[0], target)
                if isinstance(operation, Transfer)
                else Reduce(operands, target)
            )
            steps[job_index].setdefault(round_index, []).append(projected)

    jobs, placements = [], []
    offsets = [0] * ranks
    for index, (job, counts, route) in enumerate(
        zip(problem.jobs, problem.output_counts, steps, strict=True)
    ):
        outputs = []
        for rank, count in enumerate(counts):
            slots = []
            work.charge(count)
            for packed in plan.outputs[rank][offsets[rank] : offsets[rank] + count]:
                owner, slot = local[Slot(rank, packed)]
                if owner != index:
                    raise RuntimeError(
                        "joint workload solver returned another job's output"
                    )
                slots.append(slot.index)
            outputs.append(tuple(slots))
            offsets[rank] += count
        projected = Plan(
            topology, job.request, tuple(map(tuple, route.values())), tuple(outputs)
        )
        jobs.append(WorkloadJob(job.name, projected, job.release, job.deadline))
        placements.append(
            tuple(step for step, operations in route.items() for _ in operations)
        )
    return jobs, placements


def compile_joint_workload(
    topology: Topology,
    jobs: Iterable[WorkloadRequest | WorkloadReservation],
    *,
    max_rounds: int,
    max_reductions_per_rank: int | None = None,
    timeout_ms: int = exact.DEFAULT_EXACT_TIMEOUT_MS,
    max_work_items: int = DEFAULT_WORKLOAD_WORK_ITEMS,
) -> WorkloadSchedule:
    """Prove the minimum makespan over both routes and physical rounds.

    Each job can independently copy or sum its own chunks. In one round a
    transfer or reduction reads values available at the start of that round.
    All jobs compete for the same directed link, capacity-group and local
    reduction budgets. Reservations retain their original Plan and placements.
    The returned witness verifies with ``validate_workload``.
    """
    if not isinstance(topology, Topology):
        raise TypeError("joint workload planning requires a Topology")
    _integer(max_rounds, "max_rounds", 0)
    if max_reductions_per_rank is not None:
        _integer(max_reductions_per_rank, "max_reductions_per_rank", 1)
    deadline = exact._exact_deadline(timeout_ms)
    work = _Work(max_work_items)
    try:
        order, flexible, locked = _partition(
            topology, jobs, max_reductions_per_rank, work, deadline
        )
        reserved = () if locked is None else locked.plan.rounds
        if len(reserved) > max_rounds:
            raise WorkloadPlanningError(
                "infeasible", f"reserved workload requires {len(reserved)} rounds"
            )
        reserved_names = (
            () if locked is None else tuple(job.name for job in locked.jobs)
        )
        if not flexible:
            result = locked
            rounds = len(reserved)
        else:
            problem = _pack(topology, flexible, work, deadline)
            rounds, plan = _solve(
                topology,
                problem,
                reserved,
                max_rounds,
                max_reductions_per_rank,
                work,
                deadline,
            )
            routes, positions = _split(topology, problem, plan, work)
            if locked is not None:
                available = {
                    job.name: (job, positions)
                    for job, positions in zip(
                        (*routes, *locked.jobs),
                        (*positions, *locked.placements),
                        strict=True,
                    )
                }
                routes, positions = zip(
                    *(available[name] for name in order), strict=True
                )
            layout = _namespace(routes, work)
            result, _ = _placements(layout, positions, max_reductions_per_rank, work)
            if locked is None and result.plan.request != problem.request:
                raise RuntimeError(
                    "joint workload solver contradicted its combined request"
                )
        exact._budget_ms(deadline)
    except _WorkLimit as error:
        raise WorkloadPlanningError(
            "work-limit", "joint workload planning exceeds its work budget"
        ) from error
    except exact._UnreachableOutput as error:
        raise WorkloadPlanningError("infeasible", str(error)) from error
    except exact._ExactUnproved as error:
        raise WorkloadPlanningError(error.reason, str(error)) from error
    if len(result.plan.rounds) != rounds:
        raise RuntimeError("joint workload placement contradicts its proven routing")
    return replace(result, routing="joint", reserved_jobs=reserved_names)
