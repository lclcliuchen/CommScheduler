# Licensed under the MIT License.

"""Find a minimum round count for independent, fixed collective routes."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

from . import exact
from .authoring_exact import _charge_model, _earliest, _Encoding
from .bounds import _Work, _WorkLimit
from .model import Transfer, _integer
from .workload import (
    DEFAULT_WORKLOAD_WORK_ITEMS,
    WorkloadJob,
    WorkloadSchedule,
    _namespace,
    _placements,
    _sources,
)


class WorkloadPlanningError(ValueError):
    """The bounded search ended without a proven workload schedule."""

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class _ReductionResource:
    rank: int
    capacity: int


def _constraints(layout, horizon, reduction_limit, work, deadline):
    graph, releases, latest = {}, {}, {}
    users = defaultdict(list)
    positions = []
    links = {(link.source, link.target): link for link in layout.topology.links}
    groups = layout.topology.groups_by_link()
    reductions = (
        tuple(
            _ReductionResource(rank, reduction_limit)
            for rank in range(layout.topology.ranks)
        )
        if reduction_limit is not None
        else ()
    )
    for job, operations in zip(layout.jobs, layout.operations, strict=True):
        exact._budget_ms(deadline)
        outputs = {}
        previous = ()
        scheduled = []
        end = horizon if job.deadline is None else min(horizon, job.deadline)
        for stage in operations:
            if not stage:
                continue
            this_stage = []
            for operation in stage:
                index = len(graph)
                parents = {
                    outputs[slot] for slot in _sources(operation) if slot in outputs
                }
                if job.preserve_rounds:
                    parents.update(previous)
                graph[index] = parents
                releases[index] = job.release
                latest[index] = end - 1
                outputs[operation.target] = index
                this_stage.append(index)
                if isinstance(operation, Transfer):
                    edge = operation.source.rank, operation.target.rank
                    resources = (links[edge], *groups[edge])
                else:
                    resources = (
                        (reductions[operation.target.rank],) if reductions else ()
                    )
                for resource in resources:
                    users[resource].append(index)
                work.charge(1 + len(parents) + len(resources))
            previous = tuple(this_stage)
            scheduled.extend(this_stage)
        positions.append(tuple(scheduled))
    for child in reversed(graph):
        for parent in graph[child]:
            latest[parent] = min(latest[parent], latest[child] - 1)
    return graph, releases, latest, users, tuple(positions)


def _resource_floor(users, earliest):
    lower = 0
    for resource, operations in users.items():
        ordered = sorted(earliest[index] for index in operations)
        for index, release in enumerate(ordered):
            pending = len(ordered) - index
            lower = max(
                lower, release + (pending + resource.capacity - 1) // resource.capacity
            )
    return lower


def _schedule(layout, maximum, reduction_limit, work, deadline):
    graph, releases, latest, users, positions = _constraints(
        layout, maximum, reduction_limit, work, deadline
    )
    last_release = max(job.release for job in layout.jobs)
    earliest = _earliest(graph, graph, releases)
    if any(earliest[index] > latest[index] for index in graph):
        raise WorkloadPlanningError(
            "infeasible", "a workload deadline is shorter than its dependency path"
        )
    lower = max(
        last_release,
        max(earliest.values(), default=-1) + 1,
        _resource_floor(users, earliest),
    )
    if lower > maximum:
        raise WorkloadPlanningError(
            "infeasible",
            f"workload releases, dependencies and capacities need at least {lower} rounds",
        )
    # Beyond the last release, dropping idle rounds moves work earlier and
    # preserves every release, deadline, dependency, and capacity constraint.
    requested = min(maximum, last_release + len(graph))
    materializable = work.remaining - layout.topology.ranks - len(graph)
    limit = min(requested, materializable)
    if lower > limit:
        raise WorkloadPlanningError(
            "work-limit",
            f"workload work budget cannot materialize the {lower}-round lower bound",
        )
    if not graph:
        return lower, positions

    _charge_model(graph, users)
    encoding = _Encoding(graph, earliest, latest, users, deadline)
    result = exact._search(encoding, lower, limit)
    if result is None:
        if limit < requested:
            raise WorkloadPlanningError(
                "work-limit",
                f"workload was infeasible through {limit} rounds before its work limit",
            )
        raise WorkloadPlanningError(
            "infeasible",
            f"no workload placement satisfies the bounds within {limit} rounds",
        )
    horizon, model = result
    finished = encoding.positions(model)
    return horizon, tuple(tuple(finished[index] for index in row) for row in positions)


def compile_workload(
    jobs: Iterable[WorkloadJob],
    *,
    max_rounds: int,
    max_reductions_per_rank: int | None = None,
    timeout_ms: int = exact.DEFAULT_EXACT_TIMEOUT_MS,
    max_work_items: int = DEFAULT_WORKLOAD_WORK_ITEMS,
) -> WorkloadSchedule:
    """Prove a minimum makespan for the supplied job routes and time windows."""
    _integer(max_rounds, "max_rounds", 0)
    if max_reductions_per_rank is not None:
        _integer(max_reductions_per_rank, "max_reductions_per_rank", 1)
    deadline = exact._exact_deadline(timeout_ms)
    work = _Work(max_work_items)
    try:
        layout = _namespace(jobs, work)
        rounds, positions = _schedule(
            layout, max_rounds, max_reductions_per_rank, work, deadline
        )
        result, _ = _placements(layout, positions, max_reductions_per_rank, work)
    except _WorkLimit as error:
        raise WorkloadPlanningError(
            "work-limit", "workload planning exceeds its work budget"
        ) from error
    except exact._ExactUnproved as error:
        raise WorkloadPlanningError(error.reason, str(error)) from error
    if len(result.plan.rounds) != rounds:
        raise RuntimeError("workload placement contradicts its proven round minimum")
    return result
