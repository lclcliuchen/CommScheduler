# Licensed under the MIT License.

"""Compose verified collective schedules while preserving original provenance."""

from collections.abc import Iterable
from dataclasses import dataclass

from .check import validate
from .model import Collective, CustomRequest, Plan, Request, Slot, Transfer, _integer
from .planner import _Builder, _Value

DEFAULT_COMPOSITION_WORK_ITEMS = 1_000_000


@dataclass(slots=True)
class _Budget:
    remaining: int

    def use(self, units: int):
        if units > self.remaining:
            raise ValueError("composition exceeds its work item budget")
        self.remaining -= units


@dataclass(frozen=True, slots=True)
class _BoundValue:
    location: _Value
    origins: frozenset[Slot]


def _input_counts(request, ranks):
    return tuple(request.input_count(ranks, rank) for rank in range(ranks))


def _inferred_request(stages):
    if len(stages) == 2:
        first, second = (stage.request for stage in stages)
        if (
            isinstance(first, Request)
            and isinstance(second, Request)
            and first.collective is Collective.REDUCE_SCATTER
            and second.collective is Collective.ALLGATHER
            and first.chunks == second.chunks
        ):
            return Request(
                Collective.ALLREDUCE, stages[0].topology.ranks * first.chunks
            )
    return None


def _check_stage_extents(stages, budget):
    topology = stages[0].topology
    previous_counts = None
    for number, stage in enumerate(stages, 1):
        if stage.topology != topology:
            raise ValueError(f"stage {number} topology differs from stage 1")
        counts = _input_counts(stage.request, topology.ranks)
        if previous_counts is not None and counts != previous_counts:
            raise ValueError(
                f"stage {number} input counts {counts} do not match "
                f"stage {number - 1} output counts {previous_counts}"
            )
        previous_counts = tuple(map(len, stage.outputs))
        budget.use(sum(counts) + sum(previous_counts) + len(stage.rounds))
        if isinstance(stage.request, CustomRequest):
            budget.use(
                sum(
                    len(origins)
                    for row in stage.request.output_sources
                    for origins in row
                )
            )
        for operations in stage.rounds:
            for operation in operations:
                budget.use(
                    2 if isinstance(operation, Transfer) else 1 + len(operation.sources)
                )


def _check_result_extents(request, stages, original_inputs, ranks, budget):
    request.check_ranks(ranks)
    if _input_counts(request, ranks) != original_inputs:
        raise ValueError("result request input counts do not match stage 1")
    if isinstance(request, CustomRequest):
        counts = tuple(map(len, request.output_sources))
        budget.use(
            sum(len(origins) for row in request.output_sources for origins in row)
        )
    else:
        counts = (request.output_count(ranks),) * ranks
    if counts != tuple(map(len, stages[-1].outputs)):
        raise ValueError("result request output counts do not match the final stage")


def _compose_stage(builder, stage, incoming, number, budget):
    values = {
        Slot(rank, index): value
        for rank, row in enumerate(incoming)
        for index, value in enumerate(row)
    }
    for operations in stage.rounds:
        for operation in operations:
            if isinstance(operation, Transfer):
                value = values[operation.source]
                result = _BoundValue(
                    builder.transfer(value.location, operation.target.rank),
                    value.origins,
                )
            else:
                sources = [values[slot] for slot in operation.sources]
                combined = set()
                for source in sources:
                    budget.use(len(source.origins))
                    repeated = combined.intersection(source.origins)
                    if repeated:
                        origin = min(repeated)
                        raise ValueError(
                            f"stage {number} reduction at rank {operation.target.rank} "
                            f"would count original input {origin.rank}:{origin.index} twice"
                        )
                    combined.update(source.origins)
                result = _BoundValue(
                    builder.reduce([source.location for source in sources]),
                    frozenset(combined),
                )
            values[operation.target] = result
    return tuple(
        tuple(values[Slot(rank, index)] for index in row)
        for rank, row in enumerate(stage.outputs)
    )


def compose_plans(
    stages: Iterable[Plan],
    *,
    request: Request | CustomRequest | None = None,
    max_work_items: int = DEFAULT_COMPOSITION_WORK_ITEMS,
) -> Plan:
    """Bind adjacent plans' per-rank slots and reschedule their data dependencies.

    All stages share one topology and must accept exactly the previous stage's
    output count at each rank. Every stage consumes its predecessor's complete
    output contract, with no external inputs between stages. Independent work
    can overlap when ready slots and topology budgets permit it.

    Reduce-scatter followed by allgather infers an allreduce. Other chains infer
    an exact custom copy-and-sum contract unless a result request is supplied.
    """
    _integer(max_work_items, "work item budget", 1)
    stages = tuple(stages)
    if len(stages) < 2 or any(not isinstance(stage, Plan) for stage in stages):
        raise ValueError("composition requires at least two verified Plan stages")
    if request is not None and not isinstance(request, (Request, CustomRequest)):
        raise ValueError("result request must be a Request or CustomRequest")

    budget = _Budget(max_work_items)
    _check_stage_extents(stages, budget)
    topology = stages[0].topology
    first_request = stages[0].request
    input_counts = _input_counts(first_request, topology.ranks)
    result_request = request if request is not None else _inferred_request(stages)
    if result_request is not None:
        _check_result_extents(
            result_request, stages, input_counts, topology.ranks, budget
        )
    for number, stage in enumerate(stages, 1):
        try:
            validate(stage)
        except ValueError as error:
            raise ValueError(f"stage {number} is invalid: {error}") from error

    builder = _Builder(topology, first_request)
    current = tuple(
        tuple(
            _BoundValue(value, frozenset((value.slot,)))
            for value in (builder.input(rank, index) for index in range(count))
        )
        for rank, count in enumerate(input_counts)
    )
    for number, stage in enumerate(stages, 1):
        current = _compose_stage(builder, stage, current, number, budget)

    if result_request is None:
        budget.use(sum(len(value.origins) for row in current for value in row))
        result_request = CustomRequest(
            input_counts,
            tuple(
                tuple(tuple(sorted(value.origins)) for value in row) for row in current
            ),
        )
    outputs = tuple(
        tuple(value.location.slot.index for value in row) for row in current
    )
    composed = Plan(topology, result_request, tuple(builder.rounds), outputs)
    validate(composed)
    return composed
