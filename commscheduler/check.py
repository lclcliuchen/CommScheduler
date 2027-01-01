# Licensed under the MIT License.

"""An independent round interpreter and collective provenance oracle."""

from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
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


@dataclass(slots=True)
class _Usage:
    capacity: int
    transfers: int = 0
    peak: int = 0
    first_peak_round: int | None = None
    saturated_rounds: int = 0

    def record(self, index, load):
        self.transfers += load
        if load > self.peak:
            self.peak = load
            self.first_peak_round = index
        if load == self.capacity:
            self.saturated_rounds += 1


def _input_slots(plan):
    cached = plan._input_slots
    if cached is None:
        ranks = plan.topology.ranks
        cached = tuple(
            tuple(
                Slot(rank, index)
                for index in range(plan.request.input_count(ranks, rank))
            )
            for rank in range(ranks)
        )
        object.__setattr__(plan, "_input_slots", cached)
    return cached


def _output_slots(plan):
    cached = plan._output_slots
    if cached is None:
        cached = tuple(
            tuple(Slot(rank, index) for index in row)
            for rank, row in enumerate(plan.outputs)
        )
        object.__setattr__(plan, "_output_slots", cached)
    return cached


def _origin_layout(plan):
    cached = plan._origin_layout
    if cached is None:
        origins, stats = _verified_origins(plan)
        cached = (
            tuple(
                tuple(tuple(sorted(cell)) for cell in row)
                for row in origins
            ),
            stats,
        )
        object.__setattr__(plan, "_origin_layout", cached)
    return cached


def _execute(plan, state, combine, *, record_round=None):
    ranks = plan.topology.ranks
    capacity = {
        link.source * ranks + link.target: link.capacity
        for link in plan.topology.links
    }
    groups_by_link = None
    group_peaks = {}
    if plan.topology.capacity_groups:
        groups_by_link = {
            link.source * ranks + link.target: [] for link in plan.topology.links
        }
        for group in plan.topology.capacity_groups:
            for source, target in group.links:
                groups_by_link[source * ranks + target].append(group)
        group_peaks = {group.name: 0 for group in plan.topology.capacity_groups}
    transfers = reductions = peak_link_load = 0
    slots = [plan.request.input_count(ranks, rank) for rank in range(ranks)]
    states = [{} for _ in range(ranks)]
    for slot, value in state.items():
        states[slot.rank][slot.index] = value

    for index, operations in enumerate(plan.rounds):
        pending = {}
        usage = {}
        group_usage = {}
        for op in operations:
            target = op.target
            if target.rank >= ranks:
                raise ValueError(
                    f"round {index} targets rank {target.rank} outside the topology"
                )
            target_rank = states[target.rank]
            target_pending = pending.get(target.rank)
            if target.index in target_rank or (
                target_pending is not None and target.index in target_pending
            ):
                raise ValueError(
                    f"round {index} overwrites rank {target.rank} slot {target.index}"
                )

            if isinstance(op, Transfer):
                source = op.source
                edge = source.rank * ranks + target.rank
                if edge not in capacity:
                    raise ValueError(
                        f"round {index} uses missing link {source.rank}->{target.rank}"
                    )
                load = usage.get(edge, 0) + 1
                if load > capacity[edge]:
                    raise ValueError(
                        f"round {index} exceeds capacity of link {source.rank}->{target.rank}"
                    )
                usage[edge] = load
                if load > peak_link_load:
                    peak_link_load = load
                if groups_by_link is not None:
                    for group in groups_by_link[edge]:
                        name = group.name
                        group_load = group_usage.get(name, 0) + 1
                        if group_load > group.capacity:
                            raise ValueError(
                                f"round {index} exceeds shared capacity of group {name!r}"
                            )
                        group_usage[name] = group_load
                        if group_load > group_peaks[name]:
                            group_peaks[name] = group_load
                transfers += 1
                try:
                    value = states[source.rank][source.index]
                except (KeyError, IndexError):
                    raise ValueError(
                        f"round {index} reads unavailable rank {source.rank} slot {source.index}"
                    ) from None
                if target_pending is None:
                    target_pending = pending[target.rank] = {}
                target_pending[target.index] = value
            else:
                sources = op.sources
                reductions += 1
                try:
                    values = [
                        states[source.rank][source.index] for source in sources
                    ]
                except (KeyError, IndexError):
                    for source in sources:
                        rank_state = (
                            states[source.rank]
                            if source.rank < ranks
                            else None
                        )
                        if rank_state is None or source.index not in rank_state:
                            raise ValueError(
                                f"round {index} reads unavailable rank {source.rank} slot {source.index}"
                            ) from None
                    raise
                if target_pending is None:
                    target_pending = pending[target.rank] = {}
                target_pending[target.index] = combine(values)
            slots[target.rank] += 1
        for rank, changes in pending.items():
            states[rank].update(changes)
        if record_round is not None:
            record_round(index, usage, group_usage)

    outputs = []
    for rank, row in enumerate(plan.outputs):
        rank_state = states[rank]
        values = []
        for index in row:
            try:
                values.append(rank_state[index])
            except KeyError:
                raise ValueError(
                    f"rank {rank} output refers to unavailable slot {index}"
                ) from None
        outputs.append(tuple(values))
    return tuple(outputs), PlanStats(
        ranks,
        len(plan.rounds),
        transfers,
        reductions,
        peak_link_load,
        tuple(slots),
        tuple(group_peaks.items()),
    )


def _expected(plan, rank, output, slots=None):
    request = plan.request
    if isinstance(request, CustomRequest):
        return Counter(request.output_sources[rank][output])
    ranks = plan.topology.ranks
    if request.collective is Collective.BROADCAST:
        slot = slots[request.root][output] if slots is not None else Slot(request.root, output)
        return Counter((slot,))
    if request.collective is Collective.ALLGATHER:
        source, index = divmod(output, request.chunks)
        slot = slots[source][index] if slots is not None else Slot(source, index)
        return Counter((slot,))
    if request.collective is Collective.ALLTOALL:
        source, index = divmod(output, request.chunks)
        position = rank * request.chunks + index
        slot = slots[source][position] if slots is not None else Slot(source, position)
        return Counter((slot,))
    index = (
        rank * request.chunks + output
        if request.collective is Collective.REDUCE_SCATTER
        else output
    )
    if slots is not None:
        return Counter(slots[source][index] for source in range(ranks))
    return Counter(Slot(source, index) for source in range(ranks))


def _combine_origins(origins):
    if len(origins) == 2:
        left, right = origins
        if len(left) < len(right):
            left, right = right, left
        combined = left.copy()
        get = combined.get
        for slot, count in right.items():
            combined[slot] = get(slot, 0) + count
        return combined
    iterator = iter(origins)
    combined = next(iterator, None)
    if combined is None:
        return {}
    combined = combined.copy()
    get = combined.get
    for origin in iterator:
        for slot, count in origin.items():
            combined[slot] = get(slot, 0) + count
    return combined


def _verified_origins(plan, *, record_round=None):
    initial = {}
    slots = _input_slots(plan)
    for rank_slots in slots:
        for slot in rank_slots:
            initial[slot] = {slot: 1}
    outputs, stats = _execute(
        plan,
        initial,
        _combine_origins,
        record_round=record_round,
    )
    shared = _shared_expected(
        plan,
        max((len(row) for row in outputs), default=0),
        slots,
    )
    for rank, row in enumerate(outputs):
        for output, origins in enumerate(row):
            expected = (
                shared[output]
                if shared is not None
                else _expected(plan, rank, output, slots)
            )
            if not _same_origins(origins, expected):
                raise ValueError(
                    f"rank {rank} output {output} has incorrect collective provenance"
                )
    return outputs, stats


def _same_origins(left, right):
    if len(left) == len(right) and dict.__eq__(left, right):
        return True
    for key, count in right.items():
        if left.get(key, 0) != count:
            return False
    for key, count in left.items():
        if right.get(key, 0) != count:
            return False
    return True


def _shared_expected(plan, outputs_per_rank, slots=None):
    request = plan.request
    if isinstance(request, CustomRequest) or request.collective is not Collective.ALLREDUCE:
        return None
    ranks = plan.topology.ranks
    if slots is not None:
        return tuple(
            {slots[source][index]: 1 for source in range(ranks)}
            for index in range(outputs_per_rank)
        )
    return tuple(
        {Slot(source, index): 1 for source in range(ranks)}
        for index in range(outputs_per_rank)
    )


@lru_cache(maxsize=128)
def validate(plan: Plan) -> PlanStats:
    """Check memory hazards, directed links, link slots, and collective outputs."""
    _, stats = _verified_origins(plan)
    return stats


@lru_cache(maxsize=128)
def _validated_capacity(plan: Plan):
    links = {
        (link.source, link.target): _Usage(link.capacity)
        for link in plan.topology.links
    }
    groups = {
        group.name: _Usage(group.capacity) for group in plan.topology.capacity_groups
    }

    def record(index, usage, group_usage):
        for edge, load in usage.items():
            source, target = divmod(edge, plan.topology.ranks)
            links[(source, target)].record(index, load)
        for name, load in group_usage.items():
            groups[name].record(index, load)

    _, stats = _verified_origins(plan, record_round=record)
    link_rows = tuple(
        (source, target, detail)
        for (source, target), detail in sorted(links.items())
    )
    group_rows = tuple(
        (name, groups[name]) for name in sorted(groups)
    )
    return stats, link_rows, group_rows


def validate_with_capacity(plan: Plan) -> tuple[PlanStats, dict]:
    """Validate once and summarize directed link and shared group loads."""
    stats, links, groups = _validated_capacity(plan)
    return stats, {
        "links": [
            {"source": source, "target": target, **asdict(detail)}
            for source, target, detail in links
        ],
        "groups": {name: asdict(detail) for name, detail in groups},
    }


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
