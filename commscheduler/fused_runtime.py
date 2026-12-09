# Licensed under the MIT License.

"""Lower immutable receive-and-reduce traces to out-of-place Simple XML."""

from collections import Counter, defaultdict
from operator import attrgetter

from .fused_reduction import (
    DEFAULT_FUSED_WORK_ITEMS,
    FusedReductionTrace,
    ReceiveCopy,
    _shape,
    validate_fused_reduction,
)
from .model import Slot, _integer
from .runtime_protocol import RuntimeProtocol
from .runtime_reader import read_commscheduler_xml, validate_runtime_program
from .runtime_xml import (
    _MAX_BUFFER_CHUNKS,
    _MAX_CHANNELS,
    _MAX_RANKS,
    _MAX_STEPS,
    DEFAULT_XML_MAX_BYTES,
    _Address,
    _Block,
    _choose_channels,
    _fit_scratch,
    _Reference,
    _render,
    _scratch_deadline,
    _scratch_reservation_limit,
    _Step,
)


def _output_accumulators(trace, final):
    readers, previous = Counter(), {}
    for phase in trace.steps:
        for operation in phase:
            readers[operation.source] += 1
            if not isinstance(operation, ReceiveCopy):
                readers[operation.accumulator] += 1
                previous[operation.target] = operation.accumulator

    addresses = dict(final)
    for slot, address in final.items():
        while slot in previous:
            prior = previous[slot]
            # The consuming reduction orders its own read and replacement.
            # An additional reader needs the old version in separate storage.
            if prior not in previous or prior in final or readers[prior] != 1:
                break
            addresses[prior] = address
            slot = prior
    return addresses


def export_fused_reduction_xml(
    trace: FusedReductionTrace,
    *,
    channels: int = 1,
    max_bytes: int = DEFAULT_XML_MAX_BYTES,
    max_work_items: int = DEFAULT_FUSED_WORK_ITEMS,
    reuse_scratch: bool = False,
    exact_scratch: bool = False,
    max_scratch_slots: int | None = None,
    scratch_timeout_ms: int | None = None,
    accumulate_in_output: bool = False,
    max_scratch_bytes: int | None = None,
) -> str:
    """Emit a peer send paired with a receive or receive-reduce-copy.

    Receivers default to writing each accumulator to a fresh address. With
    accumulate_in_output, a chain of versions consumed only by the next
    reduction can share the final output address. Each version keeps its waits.
    Scratch reuse can assign the same address to noninterfering versions.
    Exact mode proves the minimum extent under those dependency constraints.
    A byte cap applies to the scratch reservation at the declared max_bytes.
    """
    validate_fused_reduction(trace, max_work_items=max_work_items)
    if type(accumulate_in_output) is not bool:
        raise ValueError("fused XML accumulate_in_output must be a boolean")
    deadline = _scratch_deadline(
        reuse_scratch, exact_scratch, scratch_timeout_ms, max_scratch_slots
    )
    ranks = trace.topology.ranks
    lanes = _shape(trace.topology, trace.request)
    if ranks > _MAX_RANKS or lanes > _MAX_BUFFER_CHUNKS:
        raise ValueError("fused trace exceeds the native XML rank or chunk limit")
    _integer(channels, "fused XML channels", 1)
    if channels > _MAX_CHANNELS:
        raise ValueError(f"fused XML supports at most {_MAX_CHANNELS} channels")
    _integer(max_bytes, "fused XML max_bytes", lanes + 1)
    if max_bytes >= 1 << 63:
        raise ValueError("fused XML max_bytes exceeds the signed 64-bit range")
    limit, limit_detail = _scratch_reservation_limit(
        max_scratch_slots, max_scratch_bytes, max_bytes, lanes
    )

    used_edges = {
        (op.source.rank, op.target.rank) for step in trace.steps for op in step
    }
    link_channels = _choose_channels(used_edges, channels)
    slots = {
        Slot(rank, index): _Address("i", index)
        for rank in range(ranks)
        for index in range(lanes)
    }
    final = {
        Slot(rank, index): _Address("o", offset)
        for rank, row in enumerate(trace.outputs)
        for offset, index in enumerate(row)
    }
    output_addresses = (
        _output_accumulators(trace, final) if accumulate_in_output else final
    )
    writers = {}
    steps = defaultdict(list)
    scratch = [0] * ranks

    def emit(block, kind, source, target=None):
        wait = writers.get(source)
        dependency = wait if wait is not None and wait.block != block else None
        instructions = steps[block]
        if len(instructions) == _MAX_STEPS:
            raise ValueError(
                f"rank {block.rank} exceeds the fused XML block step limit"
            )
        address = slots[source] if source is not None else None
        instructions.append(_Step(kind, address, target, 1, dependency))
        return _Reference(block, len(instructions) - 1)

    for phase in trace.steps:
        for op in sorted(phase, key=attrgetter("wire_round")):
            source, target = op.source.rank, op.target.rank
            out = output_addresses.get(op.target)
            if out is None:
                if scratch[target] == _MAX_BUFFER_CHUNKS:
                    raise ValueError(
                        f"rank {target} exceeds the fused XML scratch slot limit"
                    )
                out = _Address("s", scratch[target])
                scratch[target] += 1
            channel = link_channels[source, target]
            emit(_Block(source, channel, send=target), "s", op.source)
            receive = _Block(target, channel, recv=source)
            slots[op.target] = out
            if isinstance(op, ReceiveCopy):
                writers[op.target] = emit(receive, "r", None, out)
            else:
                writers[op.target] = emit(receive, "rrc", op.accumulator, out)

    for slot, address in final.items():
        if slots[slot] != address:
            emit(_Block(slot.rank), "cpy", slot, address)

    steps, scratch = _fit_scratch(
        steps,
        scratch,
        reuse=reuse_scratch or exact_scratch,
        deadline=deadline,
        limit=limit,
        limit_detail=limit_detail,
    )

    document = _render(
        steps,
        scratch,
        trace.request.collective.value.replace("-", "_"),
        lanes,
        (lanes,) * ranks,
        tuple(map(len, trace.outputs)),
        max_bytes,
        RuntimeProtocol.SIMPLE,
        False,
    )
    validate_runtime_program(read_commscheduler_xml(document))
    return document
