# Licensed under the MIT License.

"""Relabel native XML while retaining its peer instruction and buffer order."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from xml.etree import ElementTree as XML

from .fabric_migration import _fabric_device_mapping, _reorder_segments
from .fabric_topology import ComposedFabric, RankLocation
from .isomorphism import (
    _equivalent_under_mapping,
    _inverse_rank_mapping,
    _permute_peers,
    _rank_mapping,
    _relabel_custom_request,
)
from .message import RuntimeMessageResult
from .model import CustomRequest, Slot, _integer
from .runtime_reader import (
    _MAX_STEPS,
    _READ,
    _RECEIVE,
    _SEND,
    _WRITE,
    MAX_XML_BYTES,
    RuntimeResult,
    RuntimeStats,
    _expected_origins,
    _input_rows,
    _parse_xml,
    read_commscheduler_xml,
    validate_runtime_program,
)

_PEER_INPUTS = {"alltoall", "reduce_scatter"}
_PEER_OUTPUTS = {"allgather", "alltoall"}


@dataclass(frozen=True, slots=True)
class RuntimeRankMigration:
    """Relabeled XML, its custom contract, and the source-to-destination ranks."""

    xml: str
    request: CustomRequest | None
    source_to_target: tuple[int, ...]
    stats: RuntimeStats
    split_instructions: int = 0
    target_to_source: tuple[int, ...] = field(init=False)

    def __post_init__(self):
        mapping = _rank_mapping(self.source_to_target, self.stats.ranks)
        object.__setattr__(self, "source_to_target", mapping)
        object.__setattr__(self, "target_to_source", _inverse_rank_mapping(mapping))

    def _peer_span(self, peer_layouts, width):
        if self.stats.collective in peer_layouts:
            return self.stats.chunks_per_loop // self.stats.ranks * width
        return None

    def pack_inputs(self, values, *, elements_per_chunk: int = 1):
        """Convert source-rank numeric buffers to the relocated XML's input layout."""
        _integer(elements_per_chunk, "elements per chunk", 1)
        counts = tuple(
            self.stats.input_chunks[target] * elements_per_chunk
            for target in self.source_to_target
        )
        rows = _input_rows(values, counts)
        span = self._peer_span(_PEER_INPUTS, elements_per_chunk)
        return tuple(
            _reorder_segments(rows[source], span, self.target_to_source)
            for source in self.target_to_source
        )

    def restore_replay(
        self, result: RuntimeResult | RuntimeMessageResult
    ) -> RuntimeResult:
        """Verify destination origins and restore outputs to the original rank layout."""
        if not isinstance(result, (RuntimeResult, RuntimeMessageResult)):
            raise TypeError(
                "restoring a rank migration requires a runtime replay result"
            )
        width = (
            result.elements_per_chunk if isinstance(result, RuntimeMessageResult) else 1
        )
        _integer(width, "elements per chunk", 1)
        if (
            len(result.values) != self.stats.ranks
            or len(result.origins) != self.stats.ranks
        ):
            raise ValueError("replay result rank count differs from the relocated XML")
        input_span = self._peer_span(_PEER_INPUTS, width)
        output_span = self._peer_span(_PEER_OUTPUTS, width)
        values, origins = [], []
        for rank in self.source_to_target:
            count = self.stats.output_chunks[rank]
            if (
                len(result.values[rank]) != count * width
                or len(result.origins[rank]) != count * width
            ):
                raise ValueError(
                    f"replay outputs do not match the relocated XML buffer shape at rank {rank}"
                )
            origins_row = []
            for chunk in range(count):
                expected = _expected_origins(self.stats, rank, chunk, self.request)
                for lane in range(width):
                    scalar = chunk * width + lane
                    contributors = tuple(
                        Slot(slot.rank, slot.index * width + lane) for slot in expected
                    )
                    if result.origins[rank][scalar] != contributors:
                        raise ValueError(
                            f"replay contributors differ from the relocated XML at rank {rank} scalar {scalar}"
                        )
                    origins_row.append(
                        tuple(
                            sorted(
                                self._restore_origin(slot, input_span)
                                for slot in contributors
                            )
                        )
                    )
            values.append(
                _reorder_segments(
                    result.values[rank], output_span, self.source_to_target
                )
            )
            origins.append(
                _reorder_segments(
                    tuple(origins_row), output_span, self.source_to_target
                )
            )
        return RuntimeResult(tuple(values), tuple(origins))

    def _restore_origin(self, slot, span):
        index = (
            slot.index
            if span is None
            else _permute_peers(slot.index, span, self.target_to_source)
        )
        return Slot(self.target_to_source[slot.rank], index)


def _relabel_instruction(step, peer_buffers, span, mapping, location):
    kind = step.get("type")
    for prefix, used in (("src", _READ), ("dst", _WRITE)):
        if kind not in used or step.get(f"{prefix}buf") not in peer_buffers:
            continue
        start, count = int(step.get(f"{prefix}off")), int(step.get("cnt"))
        if _peer_crossings(start, count, span, mapping):
            raise ValueError(
                f"{location} {prefix} access spans reordered peer segments"
            )
        step.set(f"{prefix}off", str(_permute_peers(start, span, mapping)))


def _peer_crossings(start, count, span, mapping):
    first, last = start // span, (start + count - 1) // span
    return tuple(
        peer * span - start
        for peer in range(first + 1, last + 1)
        if mapping[peer] != mapping[peer - 1] + 1
    )


def relabel_commscheduler_xml(
    document: str | bytes,
    mapping: Iterable[int],
    *,
    request: CustomRequest | None = None,
    allow_input_writes: bool = False,
    split_batches: bool = False,
    split_crossings: bool = False,
) -> RuntimeRankMigration:
    """Permute ranks, remap peer-relative ranges, and verify the native XML again."""
    return _relabel_xml(
        document, mapping, request, allow_input_writes, split_batches, split_crossings
    )


def migrate_fabric_xml(
    document: str | bytes,
    source: ComposedFabric,
    target: ComposedFabric,
    *,
    replacements: Iterable[tuple[RankLocation, RankLocation]] = (),
    request: CustomRequest | None = None,
    allow_input_writes: bool = False,
    split_batches: bool = False,
    split_crossings: bool = False,
) -> RuntimeRankMigration:
    """Move validated XML between fabric devices with equivalent link constraints."""
    mapping = _fabric_xml_mapping(source, target, replacements)
    return _relabel_xml(
        document,
        mapping,
        request,
        allow_input_writes,
        split_batches,
        split_crossings,
        source.topology,
    )


def _fabric_xml_mapping(source, target, replacements):
    mapping = _fabric_device_mapping(source, target, replacements)
    if not _equivalent_under_mapping(source.topology, target.topology, mapping):
        raise ValueError(
            "XML rank mapping does not preserve the target topology constraints"
        )
    return mapping


def _check_runtime_links(root, topology):
    required = set()
    for gpu in root:
        rank = int(gpu.get("id"))
        for block in gpu:
            send, receive = int(block.get("send")), int(block.get("recv"))
            if send >= 0:
                required.add((rank, send))
            if receive >= 0:
                required.add((receive, rank))
    missing = sorted(required - {(link.source, link.target) for link in topology.links})
    if missing:
        edges = ", ".join(f"{source}->{target}" for source, target in missing)
        raise ValueError(
            f"runtime XML declares links absent from the source fabric: {edges}"
        )


def _crossing_partitions(root, peer_buffers, span, mapping):
    partitions = {}
    connections = defaultdict(lambda: ([], []))
    for gpu in root:
        rank = int(gpu.get("id"))
        for block in gpu:
            channel = int(block.get("chan"))
            send, receive = int(block.get("send")), int(block.get("recv"))
            for step in block:
                kind, count = step.get("type"), int(step.get("cnt"))
                cuts = set()
                for prefix, used in (("src", _READ), ("dst", _WRITE)):
                    if kind in used and step.get(f"{prefix}buf") in peer_buffers:
                        start = int(step.get(f"{prefix}off"))
                        cuts.update(_peer_crossings(start, count, span, mapping))
                if cuts:
                    partitions[step] = tuple(sorted(cuts))
                if kind in _SEND:
                    connections[channel, rank, send][0].append(step)
                if kind in _RECEIVE:
                    connections[channel, receive, rank][1].append(step)

    for sends, receives in connections.values():
        if not any(step in partitions for step in (*sends, *receives)):
            continue
        # Keep existing packet boundaries on both ends of the affected FIFO.
        boundaries = set()
        for queue in (sends, receives):
            offset = 0
            for step in queue:
                boundaries.update(offset + cut for cut in partitions.get(step, ()))
                offset += int(step.get("cnt"))
                boundaries.add(offset)
        ordered = sorted(boundaries)
        for queue in (sends, receives):
            offset = 0
            for step in queue:
                end = offset + int(step.get("cnt"))
                first, last = bisect_right(ordered, offset), bisect_left(ordered, end)
                if last > first:
                    partitions[step] = tuple(
                        cut - offset for cut in ordered[first:last]
                    )
                offset = end
    return partitions


def _partition_batches(root, partitions):
    if not partitions:
        return
    for gpu in root:
        ends = {}
        for block in gpu:
            local_ends = []
            size = 0
            for step in block:
                size += len(partitions.get(step, ())) + 1
                local_ends.append(size - 1)
            if size > _MAX_STEPS:
                raise ValueError(
                    f"splitting rank {gpu.get('id')} block {block.get('id')} exceeds {_MAX_STEPS} steps"
                )
            ends[int(block.get("id"))] = local_ends
        for block in gpu:
            instructions = []
            for step in block:
                count = int(step.get("cnt"))
                cuts = partitions.get(step, ())
                for first, end in zip((0, *cuts), (*cuts, count), strict=True):
                    attributes = dict(step.attrib)
                    attributes["s"] = str(len(instructions))
                    attributes["cnt"] = str(end - first)
                    if first:
                        attributes["depid"] = attributes["deps"] = "-1"
                        for prefix, used in (("src", _READ), ("dst", _WRITE)):
                            if attributes["type"] in used:
                                offset = f"{prefix}off"
                                attributes[offset] = str(
                                    int(attributes[offset]) + first
                                )
                    elif int(attributes["depid"]) >= 0:
                        peer_block = int(attributes["depid"])
                        attributes["deps"] = str(
                            ends[peer_block][int(attributes["deps"])]
                        )
                    if end < count:
                        attributes["hasdep"] = "0"
                    instructions.append(XML.Element("step", attributes))
            block[:] = instructions


def _relabel_xml(
    document,
    mapping,
    request,
    allow_input_writes,
    split_batches,
    split_crossings,
    topology=None,
):
    if type(split_batches) is not bool:
        raise TypeError("split_batches must be a boolean")
    if type(split_crossings) is not bool:
        raise TypeError("split_crossings must be a boolean")
    if split_batches and split_crossings:
        raise ValueError("split_batches and split_crossings are mutually exclusive")
    program = read_commscheduler_xml(document, allow_input_writes=allow_input_writes)
    stats = validate_runtime_program(program, request=request)
    if topology is not None and topology.ranks != stats.ranks:
        raise ValueError("runtime XML rank count differs from the source fabric")
    mapping = _rank_mapping(mapping, stats.ranks)
    peer_buffers = set()
    if stats.collective in _PEER_INPUTS:
        peer_buffers.add("i")
    if stats.collective in _PEER_OUTPUTS:
        peer_buffers.add("o")
    span = stats.chunks_per_loop // stats.ranks

    root = _parse_xml(document)
    if topology is not None:
        _check_runtime_links(root, topology)
    partitions = {}
    if split_batches:
        partitions = {
            step: tuple(range(1, count))
            for step in root.iter("step")
            if (count := int(step.get("cnt"))) > 1
        }
    elif split_crossings and peer_buffers:
        partitions = _crossing_partitions(root, peer_buffers, span, mapping)
    _partition_batches(root, partitions)
    for gpu in root:
        source = int(gpu.get("id"))
        gpu.set("id", str(mapping[source]))
        for block in gpu:
            for role in ("send", "recv"):
                peer = int(block.get(role))
                if peer >= 0:
                    block.set(role, str(mapping[peer]))
            if peer_buffers:
                for step in block:
                    location = (
                        f"rank {source} block {block.get('id')} step {step.get('s')}"
                    )
                    _relabel_instruction(step, peer_buffers, span, mapping, location)
    root[:] = sorted(root, key=lambda gpu: int(gpu.get("id")))
    XML.indent(root, space="  ")
    text = XML.tostring(root, encoding="unicode") + "\n"
    if len(text.encode("utf-8")) > MAX_XML_BYTES:
        for node in root.iter():
            node.tail = node.text = None
        text = XML.tostring(root, encoding="unicode") + "\n"
    custom = _relabel_custom_request(request, mapping) if request is not None else None
    moved = read_commscheduler_xml(text, allow_input_writes=allow_input_writes)
    moved_stats = validate_runtime_program(moved, request=custom)
    return RuntimeRankMigration(text, custom, mapping, moved_stats, len(partitions))
