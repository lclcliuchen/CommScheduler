# Licensed under the MIT License.

"""Relabel native XML while retaining its peer instruction and buffer order."""

from collections.abc import Iterable
from dataclasses import dataclass
from xml.etree import ElementTree as XML

from .isomorphism import _permute_peers, _rank_mapping, _relabel_custom_request
from .model import CustomRequest
from .runtime_reader import (
    _READ,
    _WRITE,
    MAX_XML_BYTES,
    _parse_xml,
    read_msccl_xml,
    validate_runtime_program,
)


@dataclass(frozen=True, slots=True)
class RuntimeRankMigration:
    """Relabeled XML, its custom contract, and the source-to-destination ranks."""

    xml: str
    request: CustomRequest | None
    source_to_target: tuple[int, ...]


def _relabel_instruction(step, peer_buffers, span, mapping, location):
    kind = step.get("type")
    for field, used in (("src", _READ), ("dst", _WRITE)):
        if kind not in used or step.get(f"{field}buf") not in peer_buffers:
            continue
        start, count = int(step.get(f"{field}off")), int(step.get("cnt"))
        first, last = start // span, (start + count - 1) // span
        if any(
            mapping[peer] != mapping[first] + peer - first
            for peer in range(first + 1, last + 1)
        ):
            raise ValueError(f"{location} {field} access spans reordered peer segments")
        step.set(f"{field}off", str(_permute_peers(start, span, mapping)))


def relabel_msccl_xml(
    document: str | bytes,
    mapping: Iterable[int],
    *,
    request: CustomRequest | None = None,
    allow_input_writes: bool = False,
) -> RuntimeRankMigration:
    """Permute ranks, remap peer-relative ranges, and verify the native XML again."""
    program = read_msccl_xml(document, allow_input_writes=allow_input_writes)
    stats = validate_runtime_program(program, request=request)
    mapping = _rank_mapping(mapping, stats.ranks)
    peer_buffers = set()
    if stats.collective in {"alltoall", "reduce_scatter"}:
        peer_buffers.add("i")
    if stats.collective in {"allgather", "alltoall"}:
        peer_buffers.add("o")
    span = stats.chunks_per_loop // stats.ranks

    root = _parse_xml(document)
    for gpu in root:
        source = int(gpu.get("id"))
        gpu.set("id", str(mapping[source]))
        for block in gpu:
            for field in ("send", "recv"):
                peer = int(block.get(field))
                if peer >= 0:
                    block.set(field, str(mapping[peer]))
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
    moved = read_msccl_xml(text, allow_input_writes=allow_input_writes)
    validate_runtime_program(moved, request=custom)
    return RuntimeRankMigration(text, custom, mapping)
