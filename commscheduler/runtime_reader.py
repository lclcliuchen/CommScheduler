# Licensed under the MIT License.

"""Read and replay the bounded legacy CommScheduler XML dialect on a CPU."""

import re
from collections import Counter, defaultdict, deque
from math import isfinite
from dataclasses import dataclass, field, replace
from graphlib import CycleError, TopologicalSorter
from itertools import accumulate
from operator import itemgetter
from xml.etree import ElementTree as XML

from .check import _finite_number, _numeric_sum
from .model import CustomRequest, Request, Slot
from .runtime_protocol import (
    _MAX_NATIVE_COUNT,
    RuntimeProtocol,
    _batch_profiles,
    _grid_window_upper,
    _primitive_chunk_limit,
    _runtime_protocol,
)

MAX_XML_BYTES = 2 * 1024 * 1024
_MAX_NODES = 16_384
_MAX_EVENTS = 16_384
_MAX_BATCH_PROFILE_EVENTS = 262_144
_MAX_VALUES = 16_384
_MAX_OUTPUT_ORIGINS = 262_144
_MAX_CHUNKS = 32_768
_MAX_RANKS = 1024
_MAX_BLOCKS = 128
_MAX_STEPS = 256
_MAX_REDUCTIONS = 16
_MAX_CHANNELS = 32
_MAX_PEERS = 31
_MAX_ALGORITHM_ATTRIBUTE_BYTES = 255
_BUILTINS = {"allreduce", "allgather", "alltoall", "reduce_scatter"}
_ADDRESS_BUFFER_CODES = {"i": 0, "o": 1, "s": 2, "alias": 3}
_UNVALIDATED = object()
_READ = {"s", "cpy", "re", "rrc", "rrs", "rrcs"}
_WRITE = {"r", "cpy", "re", "rcs", "rrc", "rrcs"}
_SEND = {"s", "rcs", "rrs", "rrcs"}
_RECEIVE = {"r", "rcs", "rrc", "rrs", "rrcs"}
_FUSED = {"rcs", "rrc", "rrs", "rrcs"}
_OPCODES = _READ | _WRITE | {"nop"}
_ROOT_FIELDS = (
    "name",
    "proto",
    "ngpus",
    "nchannels",
    "nchunksperloop",
    "coll",
    "inplace",
)
_STEP_FIELDS = (
    "s",
    "type",
    "srcbuf",
    "srcoff",
    "dstbuf",
    "dstoff",
    "cnt",
    "depid",
    "deps",
    "hasdep",
)
_DECIMAL = re.compile(r"-?(?:0|[1-9][0-9]*)")
_DECLARATION = re.compile(
    r"""<\?xml\s+version=(["'])1\.0\1(?:\s+encoding=(["'])(?i:utf-8)\2)?"""
    r"""(?:\s+standalone=(["'])(?:yes|no)\3)?\s*\?>"""
)


@dataclass(frozen=True, slots=True)
class RuntimeStats:
    """Declared buffer shapes and inspected instructions in one loop iteration."""

    name: str
    collective: str
    ranks: int
    channels: int
    chunks_per_loop: int
    inplace: bool
    min_bytes: int
    max_bytes: int
    input_chunks: tuple[int, ...]
    output_chunks: tuple[int, ...]
    scratch_chunks: tuple[int, ...]
    threadblocks: tuple[int, ...]
    instructions: tuple[int, ...]
    traffic: tuple[tuple[int, int, int, int], ...]
    protocol: RuntimeProtocol = RuntimeProtocol.SIMPLE
    mutates_inputs: bool = False

    @property
    def supported_max_bytes(self) -> int:
        """Exclusive XML message bound including the protocol's grid limit."""
        return _grid_window_upper(self.protocol, self.chunks_per_loop, self.max_bytes)


@dataclass(frozen=True, slots=True)
class RuntimeResult:
    """Numeric outputs and their original input slots in rank and offset order."""

    values: tuple[tuple[int | float, ...], ...]
    origins: tuple[tuple[tuple[Slot, ...], ...], ...]


@dataclass(frozen=True, slots=True)
class _Address:
    rank: int
    buffer: str
    offset: int
    _hash: int = field(init=False, repr=False, compare=False)
    _key: int = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(
            self, "_hash", hash((self.rank, self.buffer, self.offset))
        )
        object.__setattr__(
            self,
            "_key",
            (self.rank << 34)
            | (_ADDRESS_BUFFER_CODES[self.buffer] << 32)
            | self.offset,
        )

    def __hash__(self):
        return self._hash


@dataclass(frozen=True, slots=True)
class _Layout:
    rank: int
    declared: dict[str, int]
    inplace: bool
    input_shift: int = 0
    output_shift: int = 0

    def address(self, buffer, offset):
        if self.inplace and buffer in "io":
            shift = self.input_shift if buffer == "i" else self.output_shift
            return _Address(self.rank, "alias", offset + shift)
        return _Address(self.rank, buffer, offset)


@dataclass(frozen=True, slots=True)
class _Instruction:
    kind: str
    source: _Address | None
    target: _Address | None
    count: int
    dependency: tuple[int, int] | None
    publishes: bool


@dataclass(frozen=True, slots=True)
class _Block:
    rank: int
    index: int
    channel: int
    send: int
    receive: int
    instructions: tuple[_Instruction, ...]


@dataclass(frozen=True, slots=True)
class _Action:
    kind: str
    source: _Address | None
    target: _Address | None
    location: tuple[int, int, int]
    sender: int | None = None


@dataclass(frozen=True, slots=True)
class _PeerInstructions:
    channel: int
    source: int
    target: int
    sends: tuple[int, ...]
    receives: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class RuntimeProgram:
    """A parsed runtime program with a bounded peer and dependency graph."""

    stats: RuntimeStats
    _layouts: tuple[_Layout, ...]
    _actions: tuple[_Action, ...]
    _dependencies: tuple[tuple[int, ...], ...]
    _order: tuple[int, ...]
    _alias_dependencies: tuple[tuple[int, ...], ...] | None = None
    _batch_blocks: tuple[_Block, ...] = ()
    _batch_profiles: tuple[int, ...] = ()
    _peer_instructions: tuple[_PeerInstructions, ...] = ()
    _origin_cache: tuple | None = field(
        init=False, default=None, repr=False, compare=False
    )
    _schedule_cache: tuple | None = field(
        init=False, default=None, repr=False, compare=False
    )
    _address_cache: tuple | None = field(
        init=False, default=None, repr=False, compare=False
    )
    _validated_request: object = field(
        init=False, default=_UNVALIDATED, repr=False, compare=False
    )


class _BoundedTree(XML.TreeBuilder):
    depth = 0
    nodes = 0

    def start(self, tag, attrs):
        self.depth += 1
        self.nodes += 1
        if self.depth > 4 or self.nodes > _MAX_NODES:
            raise ValueError("runtime XML exceeds the depth or node limit")
        return super().start(tag, attrs)

    def end(self, tag):
        self.depth -= 1
        return super().end(tag)


def _parse_xml(document):
    if not isinstance(document, (str, bytes)):
        raise ValueError("runtime XML must be UTF-8 text or bytes")
    if len(document) > MAX_XML_BYTES:
        raise ValueError(f"runtime XML exceeds {MAX_XML_BYTES} bytes")
    try:
        if isinstance(document, str):
            if len(document.encode("utf-8")) > MAX_XML_BYTES:
                raise ValueError(f"runtime XML exceeds {MAX_XML_BYTES} bytes")
            text = document.removeprefix("\ufeff")
        else:
            text = document.decode("utf-8-sig")
    except UnicodeError as error:
        raise ValueError("runtime XML must be UTF-8") from error
    if text.startswith("<?xml"):
        declaration = _DECLARATION.match(text)
        if declaration is None:
            raise ValueError("unsupported runtime XML declaration")
        text = text[declaration.end() :]
    if "<!" in text or "<?" in text:
        raise ValueError(
            "runtime XML directives, entities and comments are unsupported"
        )
    try:
        return XML.fromstring(text, parser=XML.XMLParser(target=_BoundedTree()))
    except XML.ParseError as error:
        raise ValueError(f"invalid runtime XML: {error}") from error


def _attributes(element, tag, required, optional=()):
    if element.tag != tag:
        raise ValueError(f"expected runtime XML <{tag}>, found <{element.tag}>")
    if (element.text and element.text.strip()) or (
        element.tail and element.tail.strip()
    ):
        raise ValueError(f"unexpected text in runtime XML <{tag}>")
    attrs = element.attrib
    missing = set(required) - attrs.keys()
    unknown = attrs.keys() - set(required) - set(optional)
    if missing or unknown:
        raise ValueError(
            f"invalid <{tag}> attributes: missing {sorted(missing)}, unknown {sorted(unknown)}"
        )
    return attrs


def _number(attrs, key, minimum, maximum, default=None):
    value = attrs.get(key, default)
    if value is None or len(value) > 20 or _DECIMAL.fullmatch(value) is None:
        raise ValueError(f"runtime XML {key} must be a decimal integer")
    number = int(value)
    if not minimum <= number <= maximum:
        raise ValueError(f"runtime XML {key} must be between {minimum} and {maximum}")
    return number


def _request_for(kind, loop_chunks, ranks):
    if kind == "allreduce":
        return Request(kind, loop_chunks)
    chunks, remainder = divmod(loop_chunks, ranks)
    if remainder:
        raise ValueError(
            f"runtime XML {kind} loop chunks must divide evenly across ranks"
        )
    return Request(kind.replace("_", "-"), chunks)


def _layouts(root, collective, loop_chunks, ranks, inplace):
    if len(root) != ranks:
        raise ValueError("runtime XML GPU count does not match ngpus")
    request = (
        None if collective == "custom" else _request_for(collective, loop_chunks, ranks)
    )
    layouts, nodes, inputs, outputs = {}, {}, {}, {}
    for gpu in root:
        attrs = _attributes(gpu, "gpu", ("id", "i_chunks", "o_chunks", "s_chunks"))
        rank = _number(attrs, "id", 0, ranks - 1)
        if rank in nodes:
            raise ValueError(f"runtime XML repeats GPU {rank}")
        declared = {
            buffer: _number(attrs, f"{buffer}_chunks", 0, _MAX_CHUNKS)
            for buffer in "ios"
        }
        if request is None:
            if any(declared[buffer] not in (0, loop_chunks) for buffer in "io"):
                raise ValueError(
                    "custom runtime XML buffers must be empty or match the loop chunk count"
                )
            inputs[rank], outputs[rank] = declared["i"], declared["o"]
        else:
            inputs[rank], outputs[rank] = (
                request.input_count(ranks, rank),
                request.output_count(ranks),
            )
            for buffer, expected in (("i", inputs[rank]), ("o", outputs[rank])):
                if declared[buffer] != expected and (
                    not inplace or declared[buffer] != 0
                ):
                    raise ValueError(
                        f"rank {rank} declared {buffer} buffer disagrees with the collective layout"
                    )
        input_shift = rank * inputs[rank] if collective == "allgather" else 0
        output_shift = rank * outputs[rank] if collective == "reduce_scatter" else 0
        layouts[rank] = _Layout(rank, declared, inplace, input_shift, output_shift)
        nodes[rank] = gpu
    if max(sum(inputs.values()), sum(outputs.values())) > _MAX_VALUES:
        raise ValueError("runtime CPU input or output layout exceeds the value limit")
    return tuple(
        (nodes[rank], layouts[rank], inputs[rank], outputs[rank])
        for rank in range(ranks)
    )


def _read_address(attrs, which, layout, count, used):
    buffer = attrs[f"{which}buf"]
    offset = _number(attrs, f"{which}off", -1, _MAX_CHUNKS - 1)
    if buffer not in layout.declared:
        raise ValueError(f"unknown runtime XML buffer {buffer!r}")
    if not used:
        return None
    if offset < 0 or offset + count > layout.declared[buffer]:
        raise ValueError(
            f"rank {layout.rank} {which} buffer access exceeds its declared bounds"
        )
    return layout.address(buffer, offset)


def _read_step(step, index, layout, protocol, *, allow_input_writes):
    attrs = _attributes(step, "step", _STEP_FIELDS)
    if len(step) or _number(attrs, "s", 0, _MAX_STEPS - 1) != index:
        raise ValueError("runtime XML step indices must be consecutive leaf elements")
    kind = attrs["type"]
    if kind not in _OPCODES:
        raise ValueError(f"unsupported runtime XML opcode {kind!r}")
    count = _number(
        attrs,
        "cnt",
        0 if kind == "nop" else 1,
        0 if kind == "nop" else _MAX_NATIVE_COUNT,
    )
    if kind in _FUSED and count != 1:
        raise ValueError("fused runtime XML instructions require a single chunk")
    if protocol is not RuntimeProtocol.SIMPLE and count > 1 and kind == "re":
        raise ValueError("low-latency runtime XML reductions require a single chunk")
    depid = _number(attrs, "depid", -1, _MAX_BLOCKS - 1)
    deps = _number(attrs, "deps", -1, _MAX_STEPS - 1)
    if (depid < 0) != (deps < 0):
        raise ValueError("runtime XML dependency needs both a block and a step")
    publishes = bool(_number(attrs, "hasdep", 0, 1))
    dependency = (depid, deps) if depid >= 0 else None
    if kind == "nop" and (dependency is None or publishes):
        raise ValueError("runtime XML nop must wait without publishing")
    source = _read_address(attrs, "src", layout, count, kind in _READ)
    target = _read_address(attrs, "dst", layout, count, kind in _WRITE)
    if target is not None and not layout.inplace and target.buffer == "i":
        if not allow_input_writes:
            raise ValueError("out-of-place runtime XML may not write its input buffer")
        if count != 1 or not (
            kind == "re" or (kind in {"rrc", "rrcs"} and source == target)
        ):
            raise ValueError(
                "mutable runtime inputs only support single-chunk accumulation into the same input slot"
            )
    if (
        source
        and target
        and source.buffer == target.buffer
        and abs(source.offset - target.offset) < count
    ):
        if kind not in {"cpy", "rrc", "rrcs"} or source != target:
            raise ValueError(
                "runtime XML instruction has overlapping input and output ranges"
            )
    return _Instruction(kind, source, target, count, dependency, publishes)


def _check_block(block, protocol):
    max_dependencies = protocol.max_step_dependencies
    nops = reductions = 0
    previous = None
    for step in block.instructions:
        if step.kind == "nop":
            nops += 1
            continue
        if nops and (step.dependency is None or nops + 1 > max_dependencies):
            raise ValueError(
                "runtime XML nop chain needs a final instruction with a bounded dependency list"
            )
        nops = 0
        if (
            step.kind in _SEND
            and block.send < 0
            or step.kind in _RECEIVE
            and block.receive < 0
        ):
            raise ValueError(
                "runtime XML communication instruction has no matching peer declaration"
            )
        if step.kind == "re":
            if (
                previous is not None
                and previous.kind == "re"
                and not previous.publishes
                and step.dependency is None
                and previous.target == step.target
                and previous.source.buffer == step.source.buffer
            ):
                reductions += 1
                if previous.count != step.count or reductions > _MAX_REDUCTIONS:
                    raise ValueError(
                        "runtime XML adjacent reductions have ambiguous counts or exceed the fusion limit"
                    )
            else:
                reductions = 1
        previous = step
    if nops:
        raise ValueError(
            "runtime XML threadblock ends with an unapplied nop dependency"
        )


def _read_blocks(gpu, layout, ranks, channels, protocol, *, allow_input_writes):
    if len(gpu) > _MAX_BLOCKS:
        raise ValueError("runtime XML exceeds the per-rank threadblock limit")
    blocks = {}
    peers = Counter()
    for element in gpu:
        attrs = _attributes(element, "tb", ("id", "send", "recv", "chan"))
        index = _number(attrs, "id", 0, len(gpu) - 1)
        if index in blocks:
            raise ValueError(
                f"runtime XML repeats rank {layout.rank} threadblock {index}"
            )
        channel = _number(attrs, "chan", 0, channels - 1)
        send, receive = (
            _number(attrs, field, -1, ranks - 1) for field in ("send", "recv")
        )
        if layout.rank in (send, receive):
            raise ValueError("runtime XML threadblock peer cannot be its own rank")
        for direction, peer in enumerate((send, receive)):
            if peer >= 0:
                peers[channel, direction] += 1
                if peers[channel, direction] > _MAX_PEERS:
                    raise ValueError("runtime XML exceeds the channel peer limit")
        if len(element) > _MAX_STEPS:
            raise ValueError(
                f"runtime XML threadblock may contain at most {_MAX_STEPS} steps"
            )
        if len(element) == 0 and (send >= 0 or receive >= 0):
            raise ValueError("empty runtime XML threadblock cannot declare a peer")
        steps = tuple(
            _read_step(
                step, position, layout, protocol, allow_input_writes=allow_input_writes
            )
            for position, step in enumerate(element)
        )
        block = _Block(layout.rank, index, channel, send, receive, steps)
        _check_block(block, protocol)
        blocks[index] = block
    return tuple(blocks[index] for index in range(len(blocks)))


def _at_offset(address, offset):
    if address is None or not offset:
        return address
    return replace(address, offset=address.offset + offset)


def _packets(operations, size):
    for operation in operations:
        for offset in range(0, len(operation), size):
            yield operation[offset : offset + size]


def _actions_for(blocks, fifo_chunks, *, local_order, packet_chunks=None):
    actions, parents, barriers = [], [], []
    publish = {}
    queues = defaultdict(list)
    owners = {}
    for block in blocks:
        previous = None
        for step_index, step in enumerate(block.instructions):
            location = (block.rank, block.index, step_index)
            start = len(actions)
            end = start + max(1, step.count)
            if end > _MAX_EVENTS:
                raise ValueError("runtime XML exceeds the CPU event limit")
            for offset in range(end - start):
                actions.append(
                    _Action(
                        step.kind,
                        _at_offset(step.source, offset),
                        _at_offset(step.target, offset),
                        location,
                    )
                )
                parents.append([] if previous is None else [previous])
                previous = start + offset
            if step.dependency is not None:
                barriers.append((start, (block.rank, *step.dependency)))
            if step.publishes:
                publish[location] = end - 1
            for direction, edge in (
                ("send", (block.channel, block.rank, block.send)),
                ("receive", (block.channel, block.receive, block.rank)),
            ):
                if (direction == "send" and step.kind in _SEND) or (
                    direction == "receive" and step.kind in _RECEIVE
                ):
                    key = edge, direction
                    if owners.setdefault(key, block.index) != block.index:
                        raise ValueError(
                            "runtime XML has ambiguous peer FIFO ownership across threadblocks"
                        )
                    queues[key].append(range(start, end))
    for action, dependency in barriers:
        if dependency not in publish or dependency[:2] == actions[action].location[:2]:
            raise ValueError(
                "runtime XML wait must reference a publishing step in another threadblock on the same rank"
            )
        parents[action].append(publish[dependency])
    alias_dependencies = tuple(map(tuple, parents)) if local_order else None
    traffic, peer_instructions = [], []
    for edge in sorted({edge for edge, _ in queues}):
        sends = queues[edge, "send"]
        receives = queues[edge, "receive"]
        send_counts, receive_counts = tuple(map(len, sends)), tuple(map(len, receives))
        if send_counts != receive_counts:
            if packet_chunks is None:
                raise ValueError(
                    f"runtime XML peer FIFO instruction counts do not pair on channel {edge[0]} {edge[1]}->{edge[2]}"
                )
        peer_instructions.append(_PeerInstructions(*edge, send_counts, receive_counts))
        sends = tuple(_packets(sends, packet_chunks or 1))
        receives = tuple(_packets(receives, packet_chunks or 1))
        if tuple(map(len, sends)) != tuple(map(len, receives)):
            raise ValueError(
                f"runtime XML peer FIFO primitive counts do not pair on channel {edge[0]} {edge[1]}->{edge[2]}"
            )
        pending = deque()
        count = 0
        for sent, received in zip(sends, receives, strict=True):
            # Each peer primitive consumes one step. A conservative host
            # execution transfers its entire payload before any receive lane.
            parents[received[0]].append(sent[-1])
            if len(pending) == fifo_chunks:
                parents[sent[0]].append(pending.popleft())
            pending.append(received[-1])
            for sender, receiver in zip(sent, received, strict=True):
                actions[receiver] = replace(actions[receiver], sender=sender)
            count += len(sent)
        traffic.append((*edge, count))
    try:
        order = tuple(TopologicalSorter(dict(enumerate(parents))).static_order())
    except CycleError as error:
        raise ValueError("runtime XML dependency or bounded peer FIFO cycle") from error
    return (
        tuple(actions),
        tuple(map(tuple, parents)),
        order,
        tuple(traffic),
        alias_dependencies,
        tuple(peer_instructions),
    )


def _batch_graph(blocks, protocol, capacity):
    try:
        return _actions_for(
            blocks, protocol.fifo_chunks, local_order=True, packet_chunks=capacity
        )
    except ValueError as error:
        raise ValueError(f"low-latency batch limit {capacity}: {error}") from error


def _program_for_message(program, chunk_bytes):
    if not program._batch_profiles:
        return program
    protocol = program.stats.protocol
    capacity = min(
        program._batch_profiles[-1], _primitive_chunk_limit(protocol, chunk_bytes)
    )
    if capacity == program._batch_profiles[0]:
        return program
    actions, dependencies, order, _, local, _ = _batch_graph(
        program._batch_blocks, protocol, capacity
    )
    return replace(
        program,
        _actions=actions,
        _dependencies=dependencies,
        _order=order,
        _alias_dependencies=local,
    )


def read_commscheduler_xml(
    document: str | bytes, *, allow_input_writes: bool = False
) -> RuntimeProgram:
    """Parse peer FIFOs and optionally accept checked ReduceScatter or custom input accumulators."""
    if type(allow_input_writes) is not bool:
        raise TypeError("allow_input_writes must be a boolean")
    root = _parse_xml(document)
    attrs = _attributes(
        root, "algo", _ROOT_FIELDS, ("outofplace", "minBytes", "maxBytes")
    )
    name, collective = attrs["name"], attrs["coll"]
    # The native parser accepts the full XML attribute and separately clips
    # the runtime's display name. Keep the original label in the CPU report.
    if (
        not name.isprintable()
        or not name.strip()
        or len(name.encode("utf-8")) > _MAX_ALGORITHM_ATTRIBUTE_BYTES
    ):
        raise ValueError(
            f"runtime XML algorithm name must contain 1 to {_MAX_ALGORITHM_ATTRIBUTE_BYTES} printable UTF-8 bytes"
        )
    protocol = _runtime_protocol(attrs["proto"])
    if collective not in _BUILTINS and collective != "custom":
        raise ValueError(f"unsupported runtime XML collective {collective!r}")
    ranks = _number(attrs, "ngpus", 1, _MAX_RANKS)
    channels = _number(attrs, "nchannels", 1, _MAX_CHANNELS)
    loop_chunks = _number(attrs, "nchunksperloop", 1, _MAX_CHUNKS)
    inplace = bool(_number(attrs, "inplace", 0, 1))
    low_latency = protocol is not RuntimeProtocol.SIMPLE
    if low_latency and ranks == 1:
        raise ValueError("low-latency runtime XML requires multiple ranks")
    if (
        low_latency
        and inplace
        and collective not in {"allreduce", "allgather", "reduce_scatter"}
    ):
        raise ValueError(
            "low-latency in-place runtime XML requires allreduce, allgather, or reduce-scatter"
        )
    if "outofplace" in attrs and _number(attrs, "outofplace", 0, 1) == inplace:
        raise ValueError("runtime XML in-place and out-of-place flags are ambiguous")
    if inplace and collective == "custom":
        raise ValueError(
            "in-place custom runtime XML requires an unsupported buffer layout"
        )
    lower = _number(attrs, "minBytes", 0, (1 << 63) - 1, "0")
    upper = _number(attrs, "maxBytes", lower + 1, (1 << 63) - 1, str(128 * 1024 * 1024))
    gpu_layouts = _layouts(root, collective, loop_chunks, ranks, inplace)
    layout = tuple(entry[1] for entry in gpu_layouts)
    scratch_chunks = tuple(entry.declared["s"] for entry in layout)
    if low_latency and upper * max(scratch_chunks) >= 1 << 64:
        raise ValueError(
            "runtime XML low-latency scratch allocation exceeds native size range"
        )
    rank_blocks = tuple(
        _read_blocks(
            gpu,
            layout,
            ranks,
            channels,
            protocol,
            allow_input_writes=allow_input_writes
            and collective in {"reduce_scatter", "custom"},
        )
        for gpu, layout, _, _ in gpu_layouts
    )
    blocks = tuple(block for group in rank_blocks for block in group)
    mutates_inputs = any(
        step.target is not None and step.target.buffer == "i"
        for block in blocks
        for step in block.instructions
    )
    batched = low_latency and any(
        step.count > 1 for block in blocks for step in block.instructions
    )
    profiles = ()
    if batched:
        largest = max(
            (
                step.count
                for block in blocks
                for step in block.instructions
                if step.kind in _SEND or step.kind in _RECEIVE
            ),
            default=1,
        )
        profiles = _batch_profiles(
            protocol,
            loop_chunks,
            lower,
            _grid_window_upper(protocol, loop_chunks, upper),
            largest,
        )
        if not profiles:
            raise ValueError("low-latency batch byte window has no aligned message")
        events = sum(
            max(1, step.count) for block in blocks for step in block.instructions
        )
        if events * len(profiles) > _MAX_BATCH_PROFILE_EVENTS:
            raise ValueError(
                "low-latency batch certification exceeds the CPU profile event limit"
            )
        graph = _batch_graph(blocks, protocol, profiles[0])
        # All admitted limits share the same local flag order and flat peer
        # chunk order. Recheck progress at each limit because credits apply
        # to physical subgroups, then retain one graph for logical replay.
        for capacity in profiles[1:]:
            _batch_graph(blocks, protocol, capacity)
    else:
        graph = _actions_for(
            blocks,
            protocol.fifo_chunks,
            local_order=mutates_inputs or (low_latency and inplace),
        )
    actions, dependencies, order, traffic, alias_dependencies, peer_instructions = graph
    stats = RuntimeStats(
        name,
        collective,
        ranks,
        channels,
        loop_chunks,
        inplace,
        lower,
        upper,
        tuple(entry[2] for entry in gpu_layouts),
        tuple(entry[3] for entry in gpu_layouts),
        scratch_chunks,
        tuple(map(len, rank_blocks)),
        tuple(sum(len(block.instructions) for block in group) for group in rank_blocks),
        traffic,
        protocol,
        mutates_inputs,
    )
    return RuntimeProgram(
        stats,
        layout,
        actions,
        dependencies,
        order,
        alias_dependencies,
        blocks if batched else (),
        profiles,
        peer_instructions,
    )


def _check_contract(stats, request):
    if stats.collective != "custom":
        if request is not None:
            raise ValueError("a custom request only applies to custom runtime XML")
        return
    if not isinstance(request, CustomRequest):
        raise ValueError("custom runtime XML requires a CustomRequest")
    request.check_ranks(stats.ranks)
    if (
        request.input_counts != stats.input_chunks
        or tuple(map(len, request.output_sources)) != stats.output_chunks
    ):
        raise ValueError("custom request does not match the runtime XML buffer layout")


_NUMBER_TYPES = {int, float}
_INPUT_ROWS_CACHE = {}
_INPUT_ROWS_CACHE_LIMIT = 8


def _input_rows(inputs, expected, *, return_integral=False):
    if not isinstance(inputs, (list, tuple)) or len(inputs) != len(expected):
        raise ValueError("runtime replay requires one numeric input array per rank")
    cache_key = None
    if type(inputs) is tuple and type(expected) is tuple:
        cache_key = id(inputs)
        cached = _INPUT_ROWS_CACHE.get(cache_key)
        if (
            cached is not None
            and cached[0] is inputs
            and cached[1] == expected
            and cached[2] is return_integral
        ):
            return cached[3]
    result = []
    append = result.append
    integral = True
    cacheable = cache_key is not None
    for rank, row in enumerate(inputs):
        count = expected[rank]
        if not isinstance(row, (list, tuple)) or len(row) != count:
            raise ValueError(f"rank {rank} requires {count} runtime input values")
        if type(row) is not tuple:
            cacheable = False
        kinds = set(map(type, row))
        if not kinds <= _NUMBER_TYPES:
            raise ValueError(
                f"rank {rank} runtime inputs must contain only finite numbers"
            )
        if float in kinds:
            if not all(map(isfinite, row)):
                raise ValueError(
                    f"rank {rank} runtime inputs must contain only finite numbers"
                )
            integral = False
        append(row if type(row) is tuple else tuple(row))
    rows = tuple(result)
    value = (rows, integral) if return_integral else rows
    if cacheable:
        if len(_INPUT_ROWS_CACHE) >= _INPUT_ROWS_CACHE_LIMIT:
            _INPUT_ROWS_CACHE.pop(next(iter(_INPUT_ROWS_CACHE)), None)
        _INPUT_ROWS_CACHE[cache_key] = (inputs, expected, return_integral, value)
    return value


def _expected_origins(stats, rank, offset, request):
    if request is not None:
        return request.output_sources[rank][offset]
    kind, ranks = stats.collective, stats.ranks
    if kind == "allgather":
        return (Slot(*divmod(offset, stats.input_chunks[rank])),)
    if kind == "alltoall":
        chunks = stats.chunks_per_loop // ranks
        source, index = divmod(offset, chunks)
        return (Slot(source, rank * chunks + index),)
    index = (
        rank * stats.output_chunks[rank] + offset
        if kind == "reduce_scatter"
        else offset
    )
    return tuple(Slot(source, index) for source in range(ranks))


def _verify_output_budget(stats, request):
    if request is not None:
        terms = sum(len(origins) for row in request.output_sources for origins in row)
    else:
        multiplier = (
            stats.ranks if stats.collective in ("allreduce", "reduce_scatter") else 1
        )
        terms = multiplier * sum(stats.output_chunks)
    if terms > _MAX_OUTPUT_ORIGINS:
        raise ValueError("runtime output provenance exceeds the CPU result limit")
    return terms


def _execute(program, inputs, request):
    if not isinstance(program, RuntimeProgram):
        raise ValueError("runtime replay requires a parsed RuntimeProgram")
    stats = program.stats
    _check_contract(stats, request)
    _verify_output_budget(stats, request)
    rows = (
        _input_rows(inputs, stats.input_chunks)
        if inputs is not None
        else tuple((0,) * count for count in stats.input_chunks)
    )
    return RuntimeResult(*_execute_chunks(program, rows, request, _numeric_sum))


def _custom_input_accumulators(program, request, starts):
    writes = Counter(
        Slot(action.target.rank, action.target.offset)
        for action in program._actions
        if action.target is not None and action.target.buffer == "i"
    )
    permitted = {slot: set() for slot in writes}
    for row in request.output_sources:
        for contributors in row:
            anchors = [slot for slot in contributors if slot in permitted]
            if anchors:
                mask = sum(
                    1 << (starts[slot.rank] + slot.index) for slot in contributors
                )
                for anchor in anchors:
                    permitted[anchor].add(mask)
    if (
        sum(count * len(permitted[slot]) for slot, count in writes.items())
        > _MAX_OUTPUT_ORIGINS
    ):
        raise ValueError(
            "custom input accumulation exceeds the contributor check limit"
        )
    return permitted


def _expected_output_layout(program, request, starts):
    cached = program._origin_cache
    if cached is not None and cached[0] is request:
        return cached[1], cached[2]
    stats = program.stats
    origins_rows = []
    bits_rows = []
    for rank, count in enumerate(stats.output_chunks):
        origins_row = []
        bits_row = []
        for offset in range(count):
            expected = _expected_origins(stats, rank, offset, request)
            origins_row.append(expected)
            bits_row.append(
                sum(1 << (starts[slot.rank] + slot.index) for slot in expected)
            )
        origins_rows.append(tuple(origins_row))
        bits_rows.append(tuple(bits_row))
    origins_rows = tuple(origins_rows)
    bits_rows = tuple(bits_rows)
    object.__setattr__(
        program, "_origin_cache", (request, origins_rows, bits_rows)
    )
    return origins_rows, bits_rows


def _execution_schedule(program):
    cached = program._schedule_cache
    if cached is not None:
        return cached
    actions = program._actions
    action_bits = tuple(1 << index for index in range(len(actions)))
    ancestors = [0] * len(actions)
    alias_ancestors = (
        [0] * len(actions)
        if program._alias_dependencies is not None
        else None
    )
    for index in program._order:
        after = 0
        for parent in program._dependencies[index]:
            after |= ancestors[parent] | action_bits[parent]
        ancestors[index] = after
        if alias_ancestors is not None:
            after_alias = 0
            for parent in program._alias_dependencies[index]:
                after_alias |= alias_ancestors[parent] | action_bits[parent]
            alias_ancestors[index] = after_alias
    cached = (
        action_bits,
        tuple(ancestors),
        None if alias_ancestors is None else tuple(alias_ancestors),
    )
    object.__setattr__(program, "_schedule_cache", cached)
    return cached


def _layout_addresses(program):
    cached = program._address_cache
    if cached is not None:
        return cached
    stats = program.stats
    input_addresses = tuple(
        tuple(layout.address("i", offset) for offset in range(count))
        for layout, count in zip(
            program._layouts, stats.input_chunks, strict=True
        )
    )
    output_addresses = tuple(
        tuple(layout.address("o", offset) for offset in range(count))
        for layout, count in zip(
            program._layouts, stats.output_chunks, strict=True
        )
    )
    output_getters = []
    for row in output_addresses:
        if not row:
            output_getters.append(None)
        elif len(row) == 1:
            output_getters.append(row[0]._key)
        else:
            output_getters.append(
                itemgetter(*(address._key for address in row))
            )
    cached = (
        input_addresses,
        output_addresses,
        tuple(output_getters),
    )
    object.__setattr__(program, "_address_cache", cached)
    return cached


def _execute_chunks(program, rows, request, combine):
    """Run the checked interpreter on prepared chunk values."""
    stats = program.stats
    starts = tuple(accumulate(stats.input_chunks, initial=0))
    input_addresses, output_addresses, output_getters = _layout_addresses(
        program
    )
    if program._validated_request is request:
        memory = {
            address._key: value
            for addresses, row in zip(input_addresses, rows, strict=True)
            for address, value in zip(addresses, row, strict=True)
        }
        payloads = {}
        actions = program._actions
        for index in program._order:
            action = actions[index]
            if action.kind == "nop":
                continue
            result = (
                payloads.pop(action.sender)
                if action.sender is not None
                else None
            )
            if action.source is not None:
                source = memory[action.source._key]
                if action.kind == "re":
                    result = memory[action.target._key]
                if result is None:
                    result = source
                else:
                    result = combine((result, source))
            if action.kind in _SEND:
                payloads[index] = result
            if action.target is not None:
                memory[action.target._key] = result
        expected_origins = _expected_output_layout(
            program, request, starts
        )[0]
        values = tuple(
            ()
            if getter is None
            else (memory[getter],)
            if type(getter) is int
            else getter(memory)
            for getter in output_getters
        )
        return values, expected_origins
    memory = {
        address._key: (value, 1 << (starts[rank] + offset))
        for rank, (addresses, row) in enumerate(
            zip(input_addresses, rows, strict=True)
        )
        for offset, (address, value) in enumerate(
            zip(addresses, row, strict=True)
        )
    }
    mutable_columns = 0
    custom_accumulators = None
    if stats.mutates_inputs:
        if request is not None:
            custom_accumulators = _custom_input_accumulators(program, request, starts)
        else:
            # A ReduceScatter input column contains the same offset at all ranks.
            # Mark the rank starts so a shift selects any column without scanning it.
            mutable_columns = ((1 << (stats.ranks * stats.chunks_per_loop)) - 1) // (
                (1 << stats.chunks_per_loop) - 1
            )
    writers, readers = {}, defaultdict(int)
    payloads = {}
    action_bits, ancestors, alias_ancestors = _execution_schedule(program)
    actions = program._actions
    batch_profiles = program._batch_profiles
    mutates_inputs = stats.mutates_inputs
    for index in program._order:
        action = actions[index]
        if action.kind == "nop":
            continue
        after = ancestors[index]
        after_alias = after
        if alias_ancestors is not None:
            # Ordering an aliased host buffer access must follow a local
            # block or dependency flag, independent of remote FIFO progress.
            after_alias = alias_ancestors[index]
        here = action_bits[index]
        result = payloads.pop(action.sender) if action.sender is not None else None
        if action.source is not None:
            address = action.source
            address_key = address._key
            if address_key not in memory:
                location = action.location
                raise ValueError(
                    f"rank {location[0]} block {location[1]} step {location[2]} reads an uninitialized buffer chunk"
                )
            preceding = (
                after_alias
                if batch_profiles
                or address.buffer == "alias"
                or (mutates_inputs and address.buffer == "i")
                else after
            )
            if writers.get(address_key, 0) & ~preceding:
                location = action.location
                raise ValueError(
                    f"rank {location[0]} block {location[1]} step {location[2]} reads a buffer chunk without ordering its writer"
                )
            readers[address_key] |= here
            source = memory[address_key]
            if action.kind == "re":
                address = action.target
                address_key = address._key
                if address_key not in memory:
                    location = action.location
                    raise ValueError(
                        f"rank {location[0]} block {location[1]} step {location[2]} reads an uninitialized buffer chunk"
                    )
                preceding = (
                    after_alias
                    if batch_profiles
                    or address.buffer == "alias"
                    or (mutates_inputs and address.buffer == "i")
                    else after
                )
                if writers.get(address_key, 0) & ~preceding:
                    location = action.location
                    raise ValueError(
                        f"rank {location[0]} block {location[1]} step {location[2]} reads a buffer chunk without ordering its writer"
                    )
                readers[address_key] |= here
                result = memory[address_key]
            if result is None:
                result = source
            else:
                value, origins = result
                if origins & source[1]:
                    location = action.location
                    raise ValueError(
                        f"rank {location[0]} block {location[1]} step {location[2]} reduces an original input more than once"
                    )
                result = combine((value, source[0])), origins | source[1]
        if action.kind in _SEND:
            payloads[index] = result
        if action.target is not None:
            target = action.target
            target_key = target._key
            preceding = (
                after_alias
                if batch_profiles
                or target.buffer == "alias"
                or (mutates_inputs and target.buffer == "i")
                else after
            )
            if (writers.get(target_key, 0) | readers[target_key]) & ~(
                preceding | here
            ):
                location = action.location
                raise ValueError(
                    f"rank {location[0]} block {location[1]} step {location[2]} writes a buffer chunk without ordering its prior accesses"
                )
            if mutates_inputs and target.buffer == "i":
                previous = memory[target_key][1]
                origins = result[1]
                if custom_accumulators is not None:
                    permitted = custom_accumulators[Slot(target.rank, target.offset)]
                    if previous & ~origins or not any(
                        origins & ~mask == 0 for mask in permitted
                    ):
                        location = action.location
                        raise ValueError(
                            f"rank {location[0]} block {location[1]} step {location[2]} custom input accumulation must fit one declared output's contributors"
                        )
                elif previous & ~origins or origins & ~(
                    mutable_columns << target.offset
                ):
                    location = action.location
                    raise ValueError(
                        f"rank {location[0]} block {location[1]} step {location[2]} must preserve the original input column of the updated ReduceScatter slot"
                    )
            memory[target_key] = result
            writers[target_key] = here
            readers[target_key] = 0

    expected_origins, expected_bits = _expected_output_layout(
        program, request, starts
    )
    values = []
    for rank, count in enumerate(stats.output_chunks):
        row = []
        addresses = output_addresses[rank]
        bits_row = expected_bits[rank]
        for offset in range(count):
            address_key = addresses[offset]._key
            if address_key not in memory:
                raise ValueError(
                    f"rank {rank} runtime output {offset} is uninitialized"
                )
            value, origins = memory[address_key]
            if origins != bits_row[offset]:
                raise ValueError(
                    f"rank {rank} runtime output {offset} has incorrect collective provenance"
                )
            row.append(value)
        values.append(tuple(row))
    object.__setattr__(program, "_validated_request", request)
    return tuple(values), expected_origins


def validate_runtime_program(
    program: RuntimeProgram, *, request: CustomRequest | None = None
) -> RuntimeStats:
    """Verify initialized storage, ordered buffer accesses and collective origins."""
    _execute(program, None, request)
    return program.stats


def _written_input_chunks(program):
    written = [set() for _ in range(program.stats.ranks)]
    if program.stats.mutates_inputs:
        for action in program._actions:
            if action.target is not None and action.target.buffer == "i":
                written[action.target.rank].add(action.target.offset)
    return tuple(tuple(sorted(chunks)) for chunks in written)


def replay_runtime_program(
    program: RuntimeProgram, inputs, *, request: CustomRequest | None = None
) -> RuntimeResult:
    """Replay one loop iteration using one finite scalar per input chunk."""
    if inputs is None:
        raise ValueError("runtime replay requires numeric inputs")
    return _execute(program, inputs, request)
