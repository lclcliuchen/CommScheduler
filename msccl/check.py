# Licensed under the MIT License.

"""An independent round interpreter and collective provenance oracle."""

from collections import Counter
from dataclasses import dataclass
from math import isfinite

from .model import Collective, CustomRequest, Plan, Slot, Transfer


@dataclass(frozen=True, slots=True)
class PlanStats:
    ranks: int
    rounds: int
    transfers: int
    reductions: int
    peak_link_load: int
    slots_per_rank: tuple[int, ...]
    capacity_group_peaks: tuple[tuple[str, int], ...] = ()


def _execute(plan, state, combine):
    ranks = plan.topology.ranks
    capacity = {
        (link.source, link.target): link.capacity for link in plan.topology.links
    }
    groups_by_link = plan.topology.groups_by_link()
    group_peaks = dict.fromkeys(
        (group.name for group in plan.topology.capacity_groups), 0
    )
    transfers = reductions = peak_link_load = 0
    slots = [plan.request.input_count(ranks, rank) for rank in range(ranks)]

    for index, operations in enumerate(plan.rounds):
        pending = {}
        usage = Counter()
        group_usage = Counter()
        for op in operations:
            target = op.target
            if target.rank >= ranks:
                raise ValueError(
                    f"round {index} targets rank {target.rank} outside the topology"
                )
            if target in state or target in pending:
                raise ValueError(
                    f"round {index} overwrites rank {target.rank} slot {target.index}"
                )

            if isinstance(op, Transfer):
                sources = (op.source,)
                edge = (op.source.rank, target.rank)
                if edge not in capacity:
                    raise ValueError(
                        f"round {index} uses missing link {edge[0]}->{edge[1]}"
                    )
                usage[edge] += 1
                if usage[edge] > capacity[edge]:
                    raise ValueError(
                        f"round {index} exceeds capacity of link {edge[0]}->{edge[1]}"
                    )
                for group in groups_by_link[edge]:
                    group_usage[group.name] += 1
                    if group_usage[group.name] > group.capacity:
                        raise ValueError(
                            f"round {index} exceeds shared capacity of group {group.name!r}"
                        )
                transfers += 1
            else:
                sources = op.sources
                reductions += 1

            try:
                values = [state[source] for source in sources]
            except KeyError as error:
                missing = error.args[0]
                raise ValueError(
                    f"round {index} reads unavailable rank {missing.rank} slot {missing.index}"
                ) from None
            pending[target] = values[0] if isinstance(op, Transfer) else combine(values)
            slots[target.rank] += 1
        state.update(pending)
        peak_link_load = max(peak_link_load, max(usage.values(), default=0))
        for name, load in group_usage.items():
            group_peaks[name] = max(group_peaks[name], load)

    try:
        outputs = tuple(
            tuple(state[Slot(rank, index)] for index in row)
            for rank, row in enumerate(plan.outputs)
        )
    except KeyError as error:
        missing = error.args[0]
        raise ValueError(
            f"rank {missing.rank} output refers to unavailable slot {missing.index}"
        ) from None
    return outputs, PlanStats(
        ranks,
        len(plan.rounds),
        transfers,
        reductions,
        peak_link_load,
        tuple(slots),
        tuple(group_peaks.items()),
    )


def _expected(plan, rank, output):
    request = plan.request
    if isinstance(request, CustomRequest):
        return Counter(request.output_sources[rank][output])
    ranks = plan.topology.ranks
    if request.collective is Collective.BROADCAST:
        return Counter((Slot(request.root, output),))
    if request.collective is Collective.ALLGATHER:
        source, index = divmod(output, request.chunks)
        return Counter((Slot(source, index),))
    if request.collective is Collective.ALLTOALL:
        source, index = divmod(output, request.chunks)
        return Counter((Slot(source, rank * request.chunks + index),))
    index = (
        rank * request.chunks + output
        if request.collective is Collective.REDUCE_SCATTER
        else output
    )
    return Counter(Slot(source, index) for source in range(ranks))


def _combine_origins(origins):
    combined = Counter()
    for origin in origins:
        combined.update(origin)
    return combined


def _verified_origins(plan):
    initial = {}
    for rank in range(plan.topology.ranks):
        for index in range(plan.request.input_count(plan.topology.ranks, rank)):
            slot = Slot(rank, index)
            initial[slot] = Counter((slot,))
    outputs, stats = _execute(plan, initial, _combine_origins)
    for rank, row in enumerate(outputs):
        for output, origins in enumerate(row):
            if origins != _expected(plan, rank, output):
                raise ValueError(
                    f"rank {rank} output {output} has incorrect collective provenance"
                )
    return outputs, stats


def validate(plan: Plan) -> PlanStats:
    """Check memory hazards, directed links, link slots, and collective outputs."""
    _, stats = _verified_origins(plan)
    return stats


def _finite_number(value):
    return type(value) is int or (type(value) is float and isfinite(value))


def _numeric_sum(values):
    try:
        result = sum(values)
    except OverflowError as error:
        raise ValueError(
            "numeric reduction overflowed; symbolic validation remains available"
        ) from error
    if not _finite_number(result):
        raise ValueError("numeric reduction produced a non-finite value")
    return result


def simulate(plan: Plan, inputs) -> tuple[tuple[int | float, ...], ...]:
    """Validate and execute the plan for small finite numeric inputs."""
    ranks = plan.topology.ranks
    if not isinstance(inputs, (list, tuple)) or len(inputs) != ranks:
        raise ValueError(
            f"schedule replay requires one input list for each of the {ranks} ranks"
        )
    initial = {}
    for rank, row in enumerate(inputs):
        count = plan.request.input_count(ranks, rank)
        if not isinstance(row, (list, tuple)) or len(row) != count:
            raise ValueError(f"rank {rank} requires {count} input values")
        for index, value in enumerate(row):
            if not _finite_number(value):
                raise ValueError(f"rank {rank} input {index} must be a finite number")
            initial[Slot(rank, index)] = value
    validate(plan)
    outputs, _ = _execute(plan, initial, _numeric_sum)
    return outputs
