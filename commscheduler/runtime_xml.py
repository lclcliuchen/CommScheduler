# Licensed under the MIT License.

"""Lower validated plans to the legacy CommScheduler/NCCL interpreter dialect."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from graphlib import CycleError, TopologicalSorter
from itertools import chain, groupby, pairwise
from xml.etree import ElementTree as XML

from .check import validate
from .exact import DEFAULT_EXACT_TIMEOUT_MS, _exact_deadline
from .model import Collective, CustomRequest, Plan, Reduce, Slot, Transfer
from .runtime_protocol import (
    _MAX_NATIVE_COUNT,
    RuntimeProtocol,
    _grid_window_upper,
    _runtime_protocol,
)
from .runtime_reader import read_commscheduler_xml, validate_runtime_program
from .scratch import ScratchAllocationError, _exact_offsets, _greedy_offsets, _Lifetime

DEFAULT_XML_MAX_BYTES = 128 * 1024 * 1024
_MAX_CHANNELS = 32
# Keep a spare entry for the legacy parser's channel peer summary.
_PEERS_PER_DIRECTION = 31
_MAX_BLOCKS = 128  # A signed byte stores the dependency's block index.
_MAX_STEPS = 256
_MAX_RANKS = 1024  # GPU entries under the <algo> node.
_MAX_XML_NODES = 4096
_MAX_BUFFER_CHUNKS = 1 << 15  # A signed 16-bit offset indexes a buffer.
_MAX_REDUCE_FUSION = 16


@dataclass(frozen=True, order=True, slots=True)
class _Address:
    buffer: str
    offset: int


@dataclass(frozen=True, order=True, slots=True)
class _Block:
    rank: int
    channel: int = 0
    send: int = -1
    recv: int = -1


@dataclass(frozen=True, order=True, slots=True)
class _Reference:
    block: _Block
    index: int


@dataclass(frozen=True, slots=True)
class _Step:
    kind: str
    source: _Address | None
    target: _Address | None
    count: int
    dependency: _Reference | None


@dataclass(frozen=True, slots=True)
class _CompactStep:
    instruction: _Step
    receive: Transfer | None = None
    send: Transfer | None = None
    reduction: Reduce | None = None


def _collective_layout(plan):
    request = plan.request
    ranks = plan.topology.ranks
    inputs = tuple(request.input_count(ranks, rank) for rank in range(ranks))
    outputs = tuple(map(len, plan.outputs))
    chunks = max(*inputs, *outputs)
    if chunks > _MAX_BUFFER_CHUNKS:
        raise ValueError(
            f"CommScheduler XML buffer offsets support at most {_MAX_BUFFER_CHUNKS} chunks per buffer"
        )
    if isinstance(request, CustomRequest):
        if ranks == 1:
            raise ValueError(
                "legacy CommScheduler bypasses custom execution on single-rank communicators"
            )
        if any(count not in (0, chunks) for count in (*inputs, *outputs)):
            raise ValueError(
                "CommScheduler XML custom collectives require a common chunk count across nonempty buffers"
            )
        kind = "custom"
    else:
        if request.collective is Collective.BROADCAST:
            raise ValueError(
                "legacy CommScheduler algorithm selection cannot match a broadcast plan's fixed root"
            )
        kind = request.collective.value.replace("-", "_")
    return kind, chunks, inputs, outputs


def _choose_channels(edges, channels):
    result = {}
    sends, receives, used = Counter(), Counter(), Counter()
    for source, target in sorted(edges):
        choices = [
            channel
            for channel in range(channels)
            if sends[source, channel] < _PEERS_PER_DIRECTION
            and receives[target, channel] < _PEERS_PER_DIRECTION
        ]
        if not choices:
            raise ValueError(
                f"CommScheduler XML channel peer limit reached at link {source}->{target}"
            )
        channel = min(
            choices,
            key=lambda item: (
                sends[source, item] + receives[target, item],
                used[item],
                item,
            ),
        )
        result[source, target] = channel
        sends[source, channel] += 1
        receives[target, channel] += 1
        used[channel] += 1
    return result


def _contiguous_batches(records, max_count=_MAX_NATIVE_COUNT):
    """Combine equal-buffer contiguous source and destination chunk ranges."""
    batch = []
    for record in sorted(records, key=lambda item: (item[0], item[1])):
        if batch:
            source, target, _ = record
            first_source, first_target, _ = batch[0]
            size = len(batch)
            if (
                size == max_count
                or source != _Address(first_source.buffer, first_source.offset + size)
                or target != _Address(first_target.buffer, first_target.offset + size)
            ):
                yield batch
                batch = []
        batch.append(record)
    if batch:
        yield batch


class _Lowering:
    def __init__(self, plan, input_counts, channels, protocol, inplace, batch):
        self.plan = plan
        self.inplace = inplace
        self.inplace_gather = (
            inplace and plan.request.collective is Collective.ALLGATHER
        )
        self.max_count = (
            _MAX_NATIVE_COUNT if protocol is RuntimeProtocol.SIMPLE or batch else 1
        )
        self.max_dependencies = protocol.max_step_dependencies
        self.blocks: dict[_Block, list[_Step]] = defaultdict(list)
        self.writers: dict[Slot, _Reference] = {}
        self.scratch = [0] * plan.topology.ranks
        self.spare = {}
        self.addresses = {
            Slot(rank, offset): _Address("i", offset)
            for rank, count in enumerate(input_counts)
            for offset in range(count)
        }

        # A produced slot may live directly in its first output position.
        outputs = {}
        if not inplace or self.inplace_gather:
            for rank, indices in enumerate(plan.outputs):
                for offset, index in enumerate(indices):
                    if self.inplace_gather and offset // plan.request.chunks == rank:
                        continue
                    outputs.setdefault(Slot(rank, index), _Address("o", offset))
        edges = set()
        for round_ in plan.rounds:
            for operation in round_:
                target = operation.target
                self.addresses[target] = (
                    outputs[target] if target in outputs else self._scratch(target.rank)
                )
                if isinstance(operation, Transfer):
                    edges.add((operation.source.rank, target.rank))
        self.channels = _choose_channels(edges, channels)

    def _scratch(self, rank):
        offset = self.scratch[rank]
        if offset >= _MAX_BUFFER_CHUNKS:
            raise ValueError(f"rank {rank} exceeds the CommScheduler XML scratch offset limit")
        self.scratch[rank] += 1
        return _Address("s", offset)

    def _emit(
        self,
        block,
        kind,
        source=None,
        target=None,
        *,
        count=1,
        sources=(),
        predecessors=(),
    ):
        waits = {}
        for producer in chain(
            predecessors, (self.writers.get(slot) for slot in sources)
        ):
            if producer is not None and producer.block != block:
                # A wait for the latest step covers earlier writers in that block.
                waits[producer.block] = max(
                    producer, waits.get(producer.block, producer)
                )
        dependencies = sorted(waits.values())
        if len(dependencies) > self.max_dependencies:
            raise ValueError(
                f"rank {block.rank} exceeds the legacy CommScheduler per-step dependency limit"
            )
        steps = self.blocks[block]
        for dependency in dependencies[:-1]:
            steps.append(_Step("nop", None, None, 0, dependency))
        steps.append(
            _Step(
                kind, source, target, count, dependencies[-1] if dependencies else None
            )
        )
        if len(steps) > _MAX_STEPS:
            raise ValueError(
                f"rank {block.rank} exceeds {_MAX_STEPS} CommScheduler XML steps in one threadblock"
            )
        return _Reference(block, len(steps) - 1)

    def _send_batch(self, edge, batch):
        source, target = edge
        channel = self.channels[edge]
        first_source, first_target, _ = batch[0]
        self._emit(
            _Block(source, channel, send=target),
            "s",
            source=first_source,
            count=len(batch),
            sources=(transfer.source for _, _, transfer in batch),
        )
        return self._emit(
            _Block(target, channel, recv=source),
            "r",
            target=first_target,
            count=len(batch),
        )

    def _reduce(self, operation):
        rank = operation.target.rank
        block = _Block(rank)
        target = self.addresses[operation.target]
        first, *remaining = (self.addresses[slot] for slot in operation.sources)
        groups = (len(remaining) + _MAX_REDUCE_FUSION - 1) // _MAX_REDUCE_FUSION
        spare = None
        if groups > 1:
            if rank not in self.spare:
                self.spare[rank] = self._scratch(rank)
            spare = self.spare[rank]
        accumulator = target if groups % 2 else spare
        self._emit(block, "cpy", first, accumulator, sources=operation.sources)
        for index, source in enumerate(remaining):
            if index and index % _MAX_REDUCE_FUSION == 0:
                # Local copies break the interpreter's adjacent-reduction fusion.
                following = spare if accumulator == target else target
                self._emit(block, "cpy", accumulator, following)
                accumulator = following
            writer = self._emit(block, "re", source, accumulator)
        return writer

    def lower(self):
        for round_ in self.plan.rounds:
            transfers = defaultdict(list)
            reductions = []
            for operation in round_:
                if isinstance(operation, Reduce):
                    reductions.append(operation)
                else:
                    source, target = operation.source, operation.target
                    transfers[source.rank, target.rank].append(
                        (self.addresses[source], self.addresses[target], operation)
                    )

            pending = {}
            for edge, records in sorted(transfers.items()):
                for batch in _contiguous_batches(records, self.max_count):
                    writer = self._send_batch(edge, batch)
                    pending.update(
                        (transfer.target, writer) for _, _, transfer in batch
                    )
            for operation in reductions:
                pending[operation.target] = self._reduce(operation)
            self.writers.update(pending)

        finishes = defaultdict(list)
        if self.inplace:
            # Each rank writes its aliased result only after all of its
            # existing peer blocks have finished accessing inputs.
            for block, steps in self.blocks.items():
                if block != _Block(block.rank):
                    finishes[block.rank].append(_Reference(block, len(steps) - 1))
        for rank, output in enumerate(self.plan.outputs):
            copies = []
            for offset, index in enumerate(output):
                slot = Slot(rank, index)
                source, target = self.addresses[slot], _Address("o", offset)
                if (
                    self.inplace_gather
                    and source.buffer == "i"
                    and offset == rank * self.plan.request.chunks + source.offset
                ):
                    continue
                if source != target:
                    copies.append((source, target, slot))
            predecessors = finishes.get(rank, ())
            for batch in _contiguous_batches(copies, self.max_count):
                source, target, _ = batch[0]
                self._emit(
                    _Block(rank),
                    "cpy",
                    source,
                    target,
                    count=len(batch),
                    sources=(slot for _, _, slot in batch),
                    predecessors=predecessors,
                )
                predecessors = ()


def _fuse_receive(transfer, users, initial, outputs):
    incoming = transfer.target
    contributions = users.get(incoming, ())
    reduction = contributions[0] if len(contributions) == 1 else None
    if isinstance(reduction, Reduce):
        if len(reduction.sources) != 2 or incoming in outputs:
            return None
        first, second = reduction.sources
        local = initial.get(first if second == incoming else second)
        if local is None:
            return None
        result = reduction.target
    else:
        reduction = None
        local = None
        result = incoming

    consumers = users.get(result, ())
    if len(consumers) > 1 or any(
        not isinstance(operation, Transfer) for operation in consumers
    ):
        return None
    send = consumers[0] if consumers else None
    destination = outputs.get(result)
    if reduction is None:
        if destination is None:
            return None
        kind = "rcs" if send is not None else "r"
    elif destination is not None:
        kind = "rrcs" if send is not None else "rrc"
    elif send is not None:
        kind = "rrs"
    else:
        return None
    return _CompactStep(
        _Step(kind, local, destination, 1, None), transfer, send, reduction
    )


def _schedule_compact_blocks(blocks, queues, *, fifo_chunks, preserve_order=True):
    """Check matching transfer identities and a bounded one-channel FIFO DAG."""
    prerequisites = {}
    sends, receives = defaultdict(dict), defaultdict(dict)
    output_writers, forwarded_reads = {}, []
    for block, steps in blocks.items():
        previous = None
        for index, step in enumerate(steps):
            key = _Reference(block, index)
            prerequisites[key] = (
                [previous] if preserve_order and previous is not None else []
            )
            if step.instruction.dependency is not None:
                if not preserve_order:
                    return None
                prerequisites[key].append(step.instruction.dependency)
            previous = key
            if step.send is not None:
                sends[block.rank, block.send][step.send] = key
            if step.receive is not None:
                receives[block.recv, block.rank][step.receive] = key
            if not preserve_order:
                instruction = step.instruction
                if instruction.target is not None and instruction.target.buffer == "o":
                    output_writers[block.rank, instruction.target] = key
                if (
                    instruction.kind == "s"
                    and instruction.source is not None
                    and instruction.source.buffer == "o"
                ):
                    forwarded_reads.append((key, instruction.source))
    for key, address in forwarded_reads:
        writer = output_writers.get((key.block.rank, address))
        if writer is None:
            return None
        prerequisites[key].append(writer)
    for edge, transfers in queues.items():
        sender, receiver = sends[edge], receives[edge]
        if preserve_order:
            if tuple(sender) != tuple(transfers) or tuple(receiver) != tuple(transfers):
                return None
        else:
            expected = set(transfers)
            if sender.keys() != expected or receiver.keys() != expected:
                return None
            for queue in (sender, receiver):
                for prior, current in pairwise(queue[item] for item in transfers):
                    prerequisites[current].append(prior)
        for index, transfer in enumerate(transfers):
            prerequisites[receiver[transfer]].append(sender[transfer])
            if index >= fifo_chunks:
                # A fused primitive waits for its input and an outgoing
                # credit. Require enough credit even with atomic execution.
                prior = transfers[index - fifo_chunks]
                prerequisites[sender[transfer]].append(receiver[prior])
    graph = TopologicalSorter(prerequisites)
    if not preserve_order:
        ordered = {block: [] for block in blocks}
        try:
            for reference in graph.static_order():
                ordered[reference.block].append(
                    blocks[reference.block][reference.index]
                )
        except CycleError:
            return None
        return ordered
    try:
        graph.prepare()
    except CycleError:
        return None
    return blocks


def _split_output_forwards(blocks):
    """Separate forwarding sends where the received value has a final output slot."""
    revised = {}
    split = False
    for block, operations in blocks.items():
        steps = []
        for step in operations:
            kind = step.instruction.kind
            if kind not in {"rcs", "rrcs"}:
                steps.append(step)
                continue
            split = True
            receive = replace(step.instruction, kind="r" if kind == "rcs" else "rrc")
            send = _Step("s", receive.target, None, 1, None)
            steps.append(replace(step, instruction=receive, send=None))
            steps.append(_CompactStep(send, send=step.send))
        revised[block] = steps
    return revised if split else None


def _compact_blocks(plan, input_counts, *, inplace_kind, fifo_chunks, max_copy_count):
    initial = {
        Slot(rank, index): _Address("i", index)
        for rank, count in enumerate(input_counts)
        for index in range(count)
    }
    outputs = {}
    for rank, indices in enumerate(plan.outputs):
        for offset, index in enumerate(indices):
            slot = Slot(rank, index)
            if (
                inplace_kind is Collective.ALLGATHER
                and offset // plan.request.chunks == rank
            ):
                if initial.get(slot) != _Address("i", offset % plan.request.chunks):
                    return None
                continue
            if slot in outputs:
                return None
            outputs[slot] = _Address("o", offset)

    users = defaultdict(list)
    queues = defaultdict(list)
    positions = {}
    reductions = set()
    send_peer, receive_peer = {}, {}
    for round_index, operations in enumerate(plan.rounds):
        for index, operation in enumerate(operations):
            if isinstance(operation, Reduce):
                reductions.add(operation)
                for source in operation.sources:
                    users[source].append(operation)
                continue
            source, target = operation.source.rank, operation.target.rank
            if (
                send_peer.setdefault(source, target) != target
                or receive_peer.setdefault(target, source) != source
            ):
                return None
            users[operation.source].append(operation)
            positions[operation] = (round_index, index)
            queues[source, target].append(operation)

    timeline = defaultdict(list)
    consumed_reductions = set()
    folded_sends = set()
    for transfer in positions:
        step = _fuse_receive(transfer, users, initial, outputs)
        if step is None:
            return None
        if step.reduction is not None:
            consumed_reductions.add(step.reduction)
        if step.send is not None:
            folded_sends.add(step.send)
        round_index, index = positions[step.send or transfer]
        timeline[transfer.target.rank].append(
            ((round_index, step.send is None, index), step)
        )
    if consumed_reductions != reductions or not (folded_sends or consumed_reductions):
        return None

    for transfer, (round_index, index) in positions.items():
        if transfer in folded_sends:
            continue
        if transfer.source not in initial:
            return None
        step = _CompactStep(
            _Step("s", initial[transfer.source], None, 1, None), send=transfer
        )
        timeline[transfer.source.rank].append(((round_index, False, index), step))

    def block_for(rank):
        return _Block(
            rank, send=send_peer.get(rank, -1), recv=receive_peer.get(rank, -1)
        )

    blocks = {
        block_for(rank): [step for _, step in sorted(entries, key=lambda item: item[0])]
        for rank, entries in timeline.items()
    }
    ordered = _schedule_compact_blocks(blocks, queues, fifo_chunks=fifo_chunks)
    if ordered is None and inplace_kind is None:
        ordered = _schedule_compact_blocks(
            blocks, queues, fifo_chunks=fifo_chunks, preserve_order=False
        )
        if ordered is None:
            separated = _split_output_forwards(blocks)
            if separated is not None:
                ordered = _schedule_compact_blocks(
                    separated, queues, fifo_chunks=fifo_chunks, preserve_order=False
                )
    if ordered is None:
        return None
    result = {
        block: [step.instruction for step in steps] for block, steps in ordered.items()
    }
    initial_outputs = defaultdict(list)
    for slot, output in outputs.items():
        if slot in initial:
            initial_outputs[slot.rank].append((initial[slot], output, slot))
    for rank, copies in initial_outputs.items():
        steps = result.setdefault(block_for(rank), [])
        for batch in _contiguous_batches(copies, max_copy_count):
            source, target, _ = batch[0]
            steps.append(_Step("cpy", source, target, len(batch), None))
    for steps in result.values():
        if (
            len(steps) > _MAX_STEPS
            or 2 + len(input_counts) + len(steps) >= _MAX_XML_NODES
        ):
            return None
        if inplace_kind is Collective.ALLREDUCE:
            overwritten = set()
            for step in steps:
                if step.source is not None and step.source.buffer == "i":
                    offset = step.source.offset
                    if not overwritten.isdisjoint(range(offset, offset + step.count)):
                        return None
                if step.target is not None and step.target.buffer == "o":
                    offset = step.target.offset
                    overwritten.update(range(offset, offset + step.count))
    return result


def _compact_inplace_scatter_blocks(plan, *, fifo_chunks):
    """Fuse direct deliveries into their owners' initialized output shards."""
    ranks, chunks = plan.topology.ranks, plan.request.chunks
    peers = ranks - 1
    if (
        peers > _PEERS_PER_DIRECTION
        or chunks > _MAX_STEPS
        or 1 + ranks + 2 * peers * (chunks + 1) >= _MAX_XML_NODES
    ):
        return None

    transfers, reductions = {}, {}
    for operations in plan.rounds:
        for operation in operations:
            destination = transfers if isinstance(operation, Transfer) else reductions
            destination[operation.target] = operation
    if len(transfers) != ranks * peers * chunks or len(reductions) != ranks * chunks:
        return None

    blocks, queues = defaultdict(list), defaultdict(list)
    for rank, outputs in enumerate(plan.outputs):
        for offset, index in enumerate(outputs):
            column = rank * chunks + offset
            reduction = reductions.get(Slot(rank, index))
            if (
                reduction is None
                or len(reduction.sources) != ranks
                or reduction.sources[0] != Slot(rank, column)
            ):
                return None
            prior = None
            output = _Address("o", offset)
            for operand in reduction.sources[1:]:
                transfer = transfers.get(operand)
                if transfer is None or transfer.source.index != column:
                    return None
                # A peer's column is outside that peer's own output shard.
                peer = transfer.source.rank
                sender, receiver = _Block(peer, send=rank), _Block(rank, recv=peer)
                queues[peer, rank].append(transfer)
                blocks[sender].append(
                    _CompactStep(
                        _Step("s", _Address("i", column), None, 1, None), send=transfer
                    )
                )
                step = _Step("rrc", output, output, 1, prior)
                prior = _Reference(receiver, len(blocks[receiver]))
                blocks[receiver].append(_CompactStep(step, receive=transfer))
    if _schedule_compact_blocks(blocks, queues, fifo_chunks=fifo_chunks) is None:
        return None
    return {
        block: [step.instruction for step in steps] for block, steps in blocks.items()
    }


@dataclass(slots=True)
class _ScratchRegion:
    start: int
    end: int
    accesses: set[int]


def _rank_scratch_lifetimes(blocks):
    prerequisites, instructions = {}, {}
    reduction_runs = {}
    for block, steps in sorted(blocks.items()):
        previous = None
        for index, step in enumerate(steps):
            node = _Reference(block, index)
            prerequisites[node] = tuple(
                predecessor
                for predecessor in (previous, step.dependency)
                if predecessor is not None
            )
            instructions[node] = step
            previous = node
        for is_reduction, entries in groupby(
            enumerate(steps), key=lambda item: item[1].kind == "re"
        ):
            if is_reduction:
                members = tuple(_Reference(block, index) for index, _ in entries)
                reduction_runs.update(dict.fromkeys(members, members))
    try:
        order = tuple(TopologicalSorter(prerequisites).static_order())
    except CycleError as error:
        raise ValueError(
            "CommScheduler XML scratch reuse encountered a threadblock dependency cycle"
        ) from error
    positions = {reference: index for index, reference in enumerate(order)}
    ancestors, accesses = [], []
    for reference in order:
        preceding = 0
        for dependency in prerequisites[reference]:
            position = positions[dependency]
            preceding |= ancestors[position] | (1 << position)
        ancestors.append(preceding)
        step = instructions[reference]
        for address in (step.source, step.target):
            if address is not None and address.buffer == "s":
                # The legacy parser can fuse consecutive reductions. Treat
                # the full run as one possible primitive for memory reuse.
                accesses.extend(
                    (address.offset, address.offset + step.count, positions[member])
                    for member in reduction_runs.get(reference, (reference,))
                )

    # Each transfer keeps its original chunk count and order. Overlapping
    # ranges must move together to preserve every contiguous primitive.
    regions = []
    for start, end, index in sorted(accesses):
        if regions and start < regions[-1].end:
            regions[-1].end = max(regions[-1].end, end)
            regions[-1].accesses.add(index)
        else:
            regions.append(_ScratchRegion(start, end, {index}))

    lifetimes = []
    for region in sorted(regions, key=lambda item: (min(item.accesses), item.start)):
        # A topological order is only an enumeration. Reuse needs all prior
        # accesses to happen before every new access in the dependency graph.
        before = -1
        for index in region.accesses:
            before &= ancestors[index]
        visited = sum(1 << index for index in region.accesses)
        lifetimes.append(
            _Lifetime(region.start, region.end - region.start, visited, before)
        )
    return lifetimes


def _reuse_scratch_chunks(blocks, ranks, *, limit, deadline):
    by_rank = defaultdict(dict)
    for block, steps in blocks.items():
        by_rank[block.rank][block] = steps
    maps, scratch = [], []
    for rank in range(ranks):
        lifetimes = _rank_scratch_lifetimes(by_rank[rank])
        if deadline is None:
            offsets, extent = _greedy_offsets(lifetimes)
        else:
            try:
                offsets, extent = _exact_offsets(lifetimes, limit, deadline)
            except ScratchAllocationError as error:
                raise ScratchAllocationError(
                    error.reason, f"rank {rank}: {error}"
                ) from error
        maps.append(
            {
                item.start + index: offset + index
                for offset, item in zip(offsets, lifetimes, strict=True)
                for index in range(item.size)
            }
        )
        scratch.append(extent)
    updated = {}
    for block, steps in blocks.items():
        mapping = maps[block.rank]
        updated[block] = [
            replace(
                step,
                source=_remap_scratch(step.source, mapping),
                target=_remap_scratch(step.target, mapping),
            )
            for step in steps
        ]
    return updated, scratch


def _remap_scratch(address, mapping):
    if address is None or address.buffer != "s":
        return address
    return _Address("s", mapping[address.offset])


def _scratch_deadline(
    reuse_scratch, exact_scratch, scratch_timeout_ms, max_scratch_slots
):
    if type(reuse_scratch) is not bool:
        raise ValueError("CommScheduler XML reuse_scratch must be a boolean")
    if type(exact_scratch) is not bool:
        raise ValueError("CommScheduler XML exact_scratch must be a boolean")
    if scratch_timeout_ms is not None and not exact_scratch:
        raise ValueError("CommScheduler XML scratch_timeout_ms requires exact_scratch")
    deadline = None
    if exact_scratch:
        timeout = (
            DEFAULT_EXACT_TIMEOUT_MS
            if scratch_timeout_ms is None
            else scratch_timeout_ms
        )
        deadline = _exact_deadline(timeout)
    if max_scratch_slots is not None and (
        type(max_scratch_slots) is not int
        or not 0 <= max_scratch_slots <= _MAX_BUFFER_CHUNKS
    ):
        raise ValueError(
            f"CommScheduler XML max_scratch_slots must be an integer from 0 to {_MAX_BUFFER_CHUNKS}"
        )
    return deadline


def _scratch_reservation_limit(slots, reserved_bytes, max_bytes, loop_chunks):
    if reserved_bytes is None:
        return slots, ""
    if type(reserved_bytes) is not int or not 0 <= reserved_bytes < 1 << 64:
        raise ValueError(
            "CommScheduler XML max_scratch_bytes must be an unsigned 64-bit integer"
        )
    # Legacy registration uses floor(maxBytes * slots / nchunksPerLoop).
    # A valid product is strictly less than (reserved_bytes + 1) * loop_chunks.
    byte_limit = ((reserved_bytes + 1) * loop_chunks - 1) // max_bytes
    if slots is not None and slots < byte_limit:
        return slots, ""
    detail = f" (reservation limit of {reserved_bytes} bytes per rank at maxBytes={max_bytes})"
    return min(_MAX_BUFFER_CHUNKS, byte_limit), detail


def _fit_scratch(blocks, scratch, *, reuse, deadline, limit, limit_detail):
    if reuse and any(scratch):
        try:
            blocks, scratch = _reuse_scratch_chunks(
                blocks, len(scratch), limit=limit, deadline=deadline
            )
        except ScratchAllocationError as error:
            if limit_detail:
                raise ScratchAllocationError(
                    error.reason, f"{error}{limit_detail}"
                ) from error
            raise
    if limit is not None:
        for rank, count in enumerate(scratch):
            if count > limit:
                raise ValueError(
                    f"rank {rank} needs {count} CommScheduler XML scratch slots, exceeding the budget of {limit}{limit_detail}"
                )
    return blocks, scratch


def _render(
    block_steps,
    scratch_counts,
    kind,
    chunks,
    input_counts,
    output_counts,
    max_bytes,
    protocol,
    inplace,
):
    ranks = len(input_counts)
    by_rank = defaultdict(list)
    for block in sorted(block_steps):
        by_rank[block.rank].append(block)
    referenced = {
        step.dependency
        for steps in block_steps.values()
        for step in steps
        if step.dependency is not None
    }
    nchannels = max((block.channel for block in block_steps), default=0) + 1
    root = XML.Element(
        "algo",
        {
            "name": f"{kind}-{ranks}r-{chunks}c",
            "proto": protocol.value,
            "nchannels": str(nchannels),
            "ngpus": str(ranks),
            "nchunksperloop": str(chunks),
            "coll": kind,
            "inplace": str(int(inplace)),
            "outofplace": str(int(not inplace)),
            "minBytes": "0",
            "maxBytes": str(max_bytes),
        },
    )
    for rank, (inputs, outputs, scratch) in enumerate(
        zip(input_counts, output_counts, scratch_counts, strict=True)
    ):
        if max_bytes * scratch >= 1 << 64:
            raise ValueError(
                f"rank {rank} exceeds the CommScheduler XML scratch byte address range"
            )
        # The pinned group-launch path skips its CPU barrier for zero blocks.
        blocks = by_rank[rank] or [_Block(rank)]
        if len(blocks) > _MAX_BLOCKS:
            raise ValueError(
                f"rank {rank} exceeds the CommScheduler XML threadblock dependency index limit"
            )
        if (
            1
            + ranks
            + len(blocks)
            + sum(len(block_steps.get(block, ())) for block in blocks)
            >= _MAX_XML_NODES
        ):
            raise ValueError(
                f"rank {rank} exceeds the legacy CommScheduler XML parser node limit"
            )
        ids = {block: index for index, block in enumerate(blocks)}
        gpu = XML.SubElement(
            root,
            "gpu",
            {
                "id": str(rank),
                "i_chunks": str(inputs),
                "o_chunks": str(outputs),
                "s_chunks": str(scratch),
            },
        )
        for block in blocks:
            tb = XML.SubElement(
                gpu,
                "tb",
                {
                    "id": str(ids[block]),
                    "send": str(block.send),
                    "recv": str(block.recv),
                    "chan": str(block.channel),
                },
            )
            for index, step in enumerate(block_steps.get(block, ())):
                source, target = (
                    step.source or _Address("i", -1),
                    step.target or _Address("o", -1),
                )
                dependency = step.dependency
                XML.SubElement(
                    tb,
                    "step",
                    {
                        "s": str(index),
                        "type": step.kind,
                        "srcbuf": source.buffer,
                        "srcoff": str(source.offset),
                        "dstbuf": target.buffer,
                        "dstoff": str(target.offset),
                        "cnt": str(step.count),
                        "depid": str(ids[dependency.block])
                        if dependency is not None
                        else "-1",
                        "deps": str(dependency.index)
                        if dependency is not None
                        else "-1",
                        "hasdep": "1"
                        if _Reference(block, index) in referenced
                        else "0",
                    },
                )
    XML.indent(root, space="  ")
    return XML.tostring(root, encoding="unicode") + "\n"


def export_commscheduler_xml(
    plan: Plan,
    *,
    channels: int = 1,
    max_bytes: int | None = None,
    protocol: RuntimeProtocol | str = RuntimeProtocol.SIMPLE,
    inplace: bool = False,
    batch: bool = False,
    compact: bool = False,
    reuse_scratch: bool = False,
    max_scratch_slots: int | None = None,
    exact_scratch: bool = False,
    scratch_timeout_ms: int | None = None,
    max_scratch_bytes: int | None = None,
) -> str:
    """Export a program for the legacy CommScheduler runtime.

    Reuse scratch only where the existing whole-instruction order separates
    lifetimes. The scratch limit, if supplied, applies to each rank separately.
    Exact scratch proves minimum contiguous storage for the same dependencies
    and contiguous accesses. It uses a deadline across all ranks.
    A byte cap bounds the reservation at the emitted max_bytes window.
    Set batch to combine contiguous LL and LL128 copies and transfers.
    Supply max_bytes to widen their default window up to the grid flag limit.
    In-place AllGather leaves the caller's local shard in its output.
    In-place ReduceScatter can accumulate directly in an owned output shard.
    Staged reductions publish their results after local input reads.
    """
    protocol = _runtime_protocol(protocol)
    if type(channels) is not int or not 1 <= channels <= _MAX_CHANNELS:
        raise ValueError(
            f"CommScheduler XML channels must be an integer from 1 to {_MAX_CHANNELS}"
        )
    if max_bytes is not None and (
        type(max_bytes) is not int or not 0 < max_bytes < 1 << 63
    ):
        raise ValueError("CommScheduler XML max_bytes must be a positive signed 64-bit integer")
    if type(compact) is not bool:
        raise ValueError("CommScheduler XML compact must be a boolean")
    if type(inplace) is not bool:
        raise ValueError("CommScheduler XML inplace must be a boolean")
    if type(batch) is not bool:
        raise ValueError("CommScheduler XML batch must be a boolean")
    deadline = _scratch_deadline(
        reuse_scratch, exact_scratch, scratch_timeout_ms, max_scratch_slots
    )
    if plan.topology.ranks > _MAX_RANKS:
        raise ValueError(f"CommScheduler XML supports at most {_MAX_RANKS} ranks per algorithm")
    low_latency = protocol is not RuntimeProtocol.SIMPLE
    inplace_kind = (
        plan.request.collective
        if inplace and not isinstance(plan.request, CustomRequest)
        else None
    )
    supported_inplace = inplace_kind in (
        Collective.ALLGATHER,
        Collective.ALLREDUCE,
        Collective.REDUCE_SCATTER,
    )
    if low_latency and plan.topology.ranks == 1:
        raise ValueError("low-latency XML export requires multiple ranks")
    kind, chunks, inputs, outputs = _collective_layout(plan)
    if inplace and (not supported_inplace or plan.topology.ranks == 1):
        raise ValueError(
            "in-place XML export requires allgather, reduce-scatter, or allreduce with multiple ranks"
        )
    if max_bytes is None:
        max_bytes = DEFAULT_XML_MAX_BYTES
        step_bytes = protocol.data_bytes_per_step
        if step_bytes is not None:
            max_bytes = min(max_bytes, step_bytes * chunks + 1)
    max_bytes = _grid_window_upper(protocol, chunks, max_bytes)
    if max_bytes <= chunks:
        raise ValueError(
            "CommScheduler XML max_bytes must exceed the loop chunk count to permit a nonempty message"
        )
    limit, limit_detail = _scratch_reservation_limit(
        max_scratch_slots, max_scratch_bytes, max_bytes, chunks
    )
    validate(plan)
    blocks = None
    if compact and channels == 1:
        blocks = (
            _compact_inplace_scatter_blocks(plan, fifo_chunks=protocol.fifo_chunks)
            if inplace_kind is Collective.REDUCE_SCATTER
            else _compact_blocks(
                plan,
                inputs,
                inplace_kind=inplace_kind,
                fifo_chunks=protocol.fifo_chunks,
                max_copy_count=_MAX_NATIVE_COUNT if batch or not low_latency else 1,
            )
        )
    if blocks is not None:
        scratch = (0,) * len(inputs)
    else:
        lowered = _Lowering(plan, inputs, channels, protocol, inplace, batch)
        lowered.lower()
        blocks, scratch = lowered.blocks, lowered.scratch
    blocks, scratch = _fit_scratch(
        blocks,
        scratch,
        reuse=reuse_scratch or exact_scratch,
        deadline=deadline,
        limit=limit,
        limit_detail=limit_detail,
    )
    document = _render(
        blocks, scratch, kind, chunks, inputs, outputs, max_bytes, protocol, inplace
    )
    if reuse_scratch or exact_scratch or low_latency or inplace:
        request = plan.request if isinstance(plan.request, CustomRequest) else None
        validate_runtime_program(read_commscheduler_xml(document), request=request)
    return document
