# Licensed under the MIT License.

"""An independent round interpreter and collective provenance oracle."""

from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import chain
from math import isfinite
from operator import itemgetter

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


def _execution_layout(plan):
    cached = plan._execution_layout
    if cached is not None:
        return cached
    ranks = plan.topology.ranks
    counts = tuple(
        plan.request.input_count(ranks, rank) for rank in range(ranks)
    )
    slot_ids = {}
    next_id = 0

    def identify(rank, index):
        nonlocal next_id
        key = (rank, index)
        value = slot_ids.get(key)
        if value is None:
            value = slot_ids[key] = next_id
            next_id += 1
        return value

    input_ids = []
    input_spans = []
    for rank, count in enumerate(counts):
        start = next_id
        input_ids.append(
            tuple(identify(rank, index) for index in range(count))
        )
        input_spans.append((start, next_id))
    input_ids = tuple(input_ids)
    input_spans = tuple(input_spans)
    capacity = {
        link.source * ranks + link.target: link.capacity
        for link in plan.topology.links
    }
    groups_by_link = {}
    if plan.topology.capacity_groups:
        for link in plan.topology.links:
            groups_by_link[link.source * ranks + link.target] = []
        for group in plan.topology.capacity_groups:
            for source, target in group.links:
                groups_by_link[source * ranks + target].append(
                    (group.name, group.capacity)
                )
        groups_by_link = {
            edge: tuple(groups) for edge, groups in groups_by_link.items()
        }
    rounds = []
    fast_rounds = []
    binary_reductions = True
    for operations in plan.rounds:
        compiled = []
        transfers = []
        reductions = []
        for operation in operations:
            target = operation.target
            target_id = identify(target.rank, target.index)
            if isinstance(operation, Transfer):
                source = operation.source
                source_id = identify(source.rank, source.index)
                edge = source.rank * ranks + target.rank
                compiled.append(
                    (
                        0,
                        target.rank,
                        target.index,
                        source.rank,
                        source.index,
                        edge,
                        capacity.get(edge),
                        groups_by_link.get(edge, ()),
                    )
                )
                transfers.append((source_id, target_id))
            else:
                sources = tuple(
                    (source.rank, source.index) for source in operation.sources
                )
                compiled.append((1, target.rank, target.index, sources))
                source_ids = tuple(
                    identify(source.rank, source.index)
                    for source in operation.sources
                )
                if len(source_ids) != 2:
                    binary_reductions = False
                reductions.append((source_ids, target_id))
        rounds.append(tuple(compiled))
        fast_rounds.append((tuple(transfers), tuple(reductions)))
    outputs = []
    output_rows = []
    getters = {}
    for rank, row in enumerate(plan.outputs):
        ids = tuple(identify(rank, index) for index in row)
        output_rows.append(ids)
        if not ids:
            outputs.append(None)
        elif len(ids) == 1:
            outputs.append(ids[0])
        else:
            getter = getters.get(ids)
            if getter is None:
                getter = getters[ids] = itemgetter(*ids)
            outputs.append(getter)
    flat_transfers = (
        tuple(
            pair
            for transfers, _ in fast_rounds
            for pair in transfers
        )
        if not any(reductions for _, reductions in fast_rounds)
        else None
    )
    flat_outputs = None
    if flat_transfers is not None:
        roots = list(range(next_id))
        for source_id, target_id in flat_transfers:
            roots[target_id] = roots[source_id]
        flat_view = []
        for ids in output_rows:
            row = tuple(roots[index] for index in ids)
            if not row:
                flat_view.append(None)
            elif len(row) == 1:
                flat_view.append(row[0])
            else:
                getter = getters.get(row)
                if getter is None:
                    getter = getters[row] = itemgetter(*row)
                flat_view.append(getter)
        flat_outputs = tuple(flat_view)
    cached = (
        tuple(rounds),
        tuple(group.name for group in plan.topology.capacity_groups),
        tuple(fast_rounds),
        tuple(outputs),
        input_ids,
        next_id,
        input_spans,
        binary_reductions,
        flat_outputs,
    )
    object.__setattr__(plan, "_execution_layout", cached)
    return cached


def _execute(plan, state, combine, *, record_round=None):
    ranks = plan.topology.ranks
    rounds, group_names, _, _, _, _, _, _, _ = _execution_layout(plan)
    group_peaks = dict.fromkeys(group_names, 0)
    transfers = reductions = peak_link_load = 0
    slots = [plan.request.input_count(ranks, rank) for rank in range(ranks)]
    states = [{} for _ in range(ranks)]
    for slot, value in state.items():
        states[slot.rank][slot.index] = value

    for index, operations in enumerate(rounds):
        pending = {}
        usage = {}
        group_usage = {}
        for operation in operations:
            target_rank = operation[1]
            target_index = operation[2]
            if target_rank >= ranks:
                raise ValueError(
                    f"round {index} targets rank {target_rank} outside the topology"
                )
            target_state = states[target_rank]
            target_pending = pending.get(target_rank)
            if target_index in target_state or (
                target_pending is not None and target_index in target_pending
            ):
                raise ValueError(
                    f"round {index} overwrites rank {target_rank} slot {target_index}"
                )

            if operation[0] == 0:
                (
                    _,
                    _,
                    _,
                    source_rank,
                    source_index,
                    edge,
                    limit,
                    groups,
                ) = operation
                if limit is None:
                    raise ValueError(
                        f"round {index} uses missing link {source_rank}->{target_rank}"
                    )
                load = usage.get(edge, 0) + 1
                if load > limit:
                    raise ValueError(
                        f"round {index} exceeds capacity of link {source_rank}->{target_rank}"
                    )
                usage[edge] = load
                if load > peak_link_load:
                    peak_link_load = load
                if groups:
                    for name, capacity in groups:
                        group_load = group_usage.get(name, 0) + 1
                        if group_load > capacity:
                            raise ValueError(
                                f"round {index} exceeds shared capacity of group {name!r}"
                            )
                        group_usage[name] = group_load
                        if group_load > group_peaks[name]:
                            group_peaks[name] = group_load
                transfers += 1
                try:
                    value = states[source_rank][source_index]
                except (KeyError, IndexError):
                    raise ValueError(
                        f"round {index} reads unavailable rank {source_rank} slot {source_index}"
                    ) from None
                if target_pending is None:
                    target_pending = pending[target_rank] = {}
                target_pending[target_index] = value
            else:
                _, _, _, sources = operation
                reductions += 1
                try:
                    values = [
                        states[source_rank][source_index]
                        for source_rank, source_index in sources
                    ]
                except (KeyError, IndexError):
                    for source_rank, source_index in sources:
                        if (
                            source_rank >= ranks
                            or source_index not in states[source_rank]
                        ):
                            raise ValueError(
                                f"round {index} reads unavailable rank {source_rank} slot {source_index}"
                            ) from None
                    raise
                if target_pending is None:
                    target_pending = pending[target_rank] = {}
                target_pending[target_index] = combine(values)
            slots[target_rank] += 1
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


def _execute_validated(plan, states, combine, width):
    _, _, rounds, outputs, _, _, _, _, flat_outputs = _execution_layout(plan)
    # Validation rejects overwrites and ensures every source exists before its
    # round, so validated plans can write directly without a pending snapshot.
    if flat_outputs is not None:
        result = []
        append = result.append
        if width == 1:
            first = itemgetter(0)
            previous_getter = previous_value = None
            for getter in flat_outputs:
                if getter is None:
                    append(())
                elif type(getter) is int:
                    append(states[getter])
                elif getter is previous_getter:
                    append(previous_value)
                else:
                    previous_getter = getter
                    previous_value = tuple(map(first, getter(states)))
                    append(previous_value)
            return tuple(result)
        previous_getter = previous_value = None
        for getter in flat_outputs:
            if getter is None:
                append(())
            elif type(getter) is int:
                append(states[getter])
            elif getter is previous_getter:
                append(previous_value)
            else:
                previous_getter = getter
                previous_value = tuple(chain.from_iterable(getter(states)))
                append(previous_value)
        return tuple(result)
    for transfers, reductions in rounds:
        for source_id, target_id in transfers:
            states[target_id] = states[source_id]
        for source_ids, target_id in reductions:
            states[target_id] = combine([states[key] for key in source_ids])
    if width == 1:
        first = itemgetter(0)
        result = []
        append = result.append
        for getter in outputs:
            if getter is None:
                append(())
            elif type(getter) is int:
                append(states[getter])
            else:
                append(tuple(map(first, getter(states))))
        return tuple(result)
    result = []
    append = result.append
    for getter in outputs:
        if getter is None:
            append(())
        elif type(getter) is int:
            append(states[getter])
        else:
            append(tuple(chain.from_iterable(getter(states))))
    return tuple(result)


def _execute_validated_scalars(plan, states, combine, *, integral=False):
    _, _, rounds, outputs, _, _, _, all_binary, flat_outputs = (
        _execution_layout(plan)
    )
    if flat_outputs is not None:
        result = []
        append = result.append
        previous_getter = previous_value = None
        for getter in flat_outputs:
            if getter is None:
                append(())
            elif type(getter) is int:
                append((states[getter],))
            elif getter is previous_getter:
                append(previous_value)
            else:
                previous_getter = getter
                previous_value = getter(states)
                append(previous_value)
        return tuple(result)
    if combine is _numeric_sum and all_binary:
        if integral:
            for transfers, reductions in rounds:
                for source_id, target_id in transfers:
                    states[target_id] = states[source_id]
                for source_ids, target_id in reductions:
                    states[target_id] = (
                        states[source_ids[0]] + states[source_ids[1]]
                    )
        else:
            for transfers, reductions in rounds:
                for source_id, target_id in transfers:
                    states[target_id] = states[source_id]
                for source_ids, target_id in reductions:
                    left = states[source_ids[0]]
                    right = states[source_ids[1]]
                    if left or right:
                        value = left + right
                    else:
                        try:
                            value = sum((left, right))
                        except OverflowError as error:
                            raise ValueError(
                                "numeric reduction overflowed; symbolic validation "
                                "remains available"
                            ) from error
                    if type(value) is not int and (
                        type(value) is not float or not isfinite(value)
                    ):
                        raise ValueError(
                            "numeric reduction produced a non-finite value"
                        )
                    states[target_id] = value
    elif combine is _numeric_sum:
        for transfers, reductions in rounds:
            for source_id, target_id in transfers:
                states[target_id] = states[source_id]
            for source_ids, target_id in reductions:
                if len(source_ids) == 2:
                    values = (
                        states[source_ids[0]],
                        states[source_ids[1]],
                    )
                else:
                    values = [states[key] for key in source_ids]
                try:
                    value = sum(values)
                except OverflowError as error:
                    raise ValueError(
                        "numeric reduction overflowed; symbolic validation "
                        "remains available"
                    ) from error
                if type(value) is not int and (
                    type(value) is not float or not isfinite(value)
                ):
                    raise ValueError(
                        "numeric reduction produced a non-finite value"
                    )
                states[target_id] = value
    else:
        for transfers, reductions in rounds:
            for source_id, target_id in transfers:
                states[target_id] = states[source_id]
            for source_ids, target_id in reductions:
                if len(source_ids) == 2:
                    states[target_id] = combine(
                        (states[source_ids[0]], states[source_ids[1]])
                    )
                else:
                    states[target_id] = combine(
                        [states[key] for key in source_ids]
                    )
    result = []
    append = result.append
    for getter in outputs:
        if getter is None:
            append(())
        elif type(getter) is int:
            append((states[getter],))
        else:
            append(getter(states))
    return tuple(result)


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
