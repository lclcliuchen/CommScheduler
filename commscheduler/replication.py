# Licensed under the MIT License.

"""Replicate verified collective schedules across independent message chunks."""

from collections import Counter
from dataclasses import dataclass, replace

from .check import validate
from .model import CustomRequest, Plan, Slot, Transfer, _integer
from .planner import _Builder

DEFAULT_MAX_WORK_ITEMS = 1_000_000
_MAX_BUFFER_CHUNKS = 1 << 15  # Keep each buffer addressable by signed XML offsets.


@dataclass(frozen=True, slots=True)
class _Layout:
    instances: int
    interleaved: bool

    def index(self, index: int, width: int, instance: int) -> int:
        group, offset = divmod(index, width)
        first = group * width * self.instances
        if self.interleaved:
            return first + offset * self.instances + instance
        return first + instance * width + offset


def _check_extents(plan, layout, input_counts, max_work_items):
    scratch = Counter()
    operands = 0
    for operations in plan.rounds:
        for operation in operations:
            scratch[operation.target.rank] += 1
            operands += 1 if isinstance(operation, Transfer) else len(operation.sources)

    total = operands + sum(scratch.values())
    for rank, row in enumerate(plan.outputs):
        for description, size in (
            ("input", input_counts[rank]),
            ("output", len(row)),
            ("scratch", scratch[rank]),
        ):
            extent = size * layout.instances
            if extent > _MAX_BUFFER_CHUNKS:
                raise ValueError(
                    f"rank {rank} expanded {description} extent {extent} exceeds "
                    f"{_MAX_BUFFER_CHUNKS} chunks"
                )
            total += size
    if isinstance(plan.request, CustomRequest):
        total += sum(
            len(sources) for row in plan.request.output_sources for sources in row
        )
    if total * layout.instances > max_work_items:
        raise ValueError(
            f"expanded plan exceeds the budget of {max_work_items} work items"
        )


def _replicate_request(request, layout):
    if not isinstance(request, CustomRequest):
        return replace(request, chunks=request.chunks * layout.instances)

    inputs = tuple(count * layout.instances for count in request.input_counts)
    outputs = []
    for row in request.output_sources:
        width = len(row)
        expanded = [()] * (width * layout.instances)
        for index, origins in enumerate(row):
            for instance in range(layout.instances):
                expanded[layout.index(index, width, instance)] = tuple(
                    Slot(
                        source.rank,
                        layout.index(
                            source.index, request.input_counts[source.rank], instance
                        ),
                    )
                    for source in origins
                )
        outputs.append(tuple(expanded))
    return CustomRequest(inputs, tuple(outputs))


def expand_plan_instances(
    plan: Plan,
    instances: int,
    *,
    layout: str = "blocked",
    max_work_items: int = DEFAULT_MAX_WORK_ITEMS,
) -> Plan:
    """Repeat a schedule's data flow and reschedule transfers against shared capacity.

    Blocked layout keeps each instance's chunks adjacent within a collective
    peer segment. Interleaved layout instead keeps each chunk's instances
    adjacent. Custom requests use a separate extent for each rank's inputs and
    outputs. Plan ordering within an instance follows data dependencies.
    """
    if not isinstance(plan, Plan):
        raise ValueError("instance expansion requires a Plan")
    _integer(instances, "instance count", 1)
    _integer(max_work_items, "work item budget", 1)
    if layout not in ("blocked", "interleaved"):
        raise ValueError("instance layout must be blocked or interleaved")

    ranks = plan.topology.ranks
    mapping = _Layout(instances, interleaved=layout == "interleaved")
    input_counts = tuple(plan.request.input_count(ranks, rank) for rank in range(ranks))
    _check_extents(plan, mapping, input_counts, max_work_items)
    validate(plan)
    if instances == 1:
        return plan

    request = _replicate_request(plan.request, mapping)
    if isinstance(plan.request, CustomRequest):
        input_widths = input_counts
        output_widths = tuple(len(row) for row in plan.outputs)
    else:
        input_widths = output_widths = (plan.request.chunks,) * ranks

    replicas = [{} for _ in range(instances)]
    builder = _Builder(plan.topology, request)

    def value_at(slot, instance):
        if slot.index < input_counts[slot.rank]:
            index = mapping.index(slot.index, input_widths[slot.rank], instance)
            return builder.input(slot.rank, index)
        return replicas[instance][slot]

    for operations in filter(None, plan.rounds):
        for instance in range(instances):
            for operation in operations:
                if isinstance(operation, Transfer):
                    result = builder.transfer(
                        value_at(operation.source, instance), operation.target.rank
                    )
                else:
                    sources = [
                        value_at(source, instance) for source in operation.sources
                    ]
                    result = builder.reduce(sources)
                replicas[instance][operation.target] = result

    outputs = []
    for rank, row in enumerate(plan.outputs):
        expanded = [0] * (len(row) * instances)
        for index, slot_index in enumerate(row):
            slot = Slot(rank, slot_index)
            for instance in range(instances):
                value = value_at(slot, instance)
                expanded[mapping.index(index, output_widths[rank], instance)] = (
                    value.slot.index
                )
        outputs.append(tuple(expanded))
    result = Plan(plan.topology, request, tuple(builder.rounds), tuple(outputs))
    validate(result)
    return result
