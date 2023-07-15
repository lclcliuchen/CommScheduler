# Licensed under the MIT License.

"""Inspect one native custom collective call using its verified XML layout."""

from dataclasses import dataclass

from .catalog import CatalogQuery
from .catalog_memory import _registration_scratch_bytes
from .message import _check_program_query
from .model import CustomRequest, Topology
from .runtime_protocol import RuntimeProtocol
from .runtime_reader import (
    RuntimeProgram,
    _program_for_message,
    _written_input_chunks,
    validate_runtime_program,
)
from .scalars import DType, _element_bytes


@dataclass(frozen=True, slots=True)
class CustomLaunchRank:
    """Logical buffer lengths and separate device allocations for one rank."""

    rank: int
    input_elements: int
    output_elements: int
    send_allocation_bytes: int
    receive_allocation_bytes: int
    scratch_bytes: int
    registered_scratch_bytes: int
    written_input_chunks: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class CustomLaunch:
    """Verified layout and scalar count for a single custom invocation."""

    name: str
    count: int
    dtype: DType
    message_bytes: int
    protocol: RuntimeProtocol
    elements_per_chunk: int
    by_rank: tuple[CustomLaunchRank, ...]


def inspect_custom_launch(
    program: RuntimeProgram,
    request: CustomRequest,
    *,
    count: int,
    dtype: DType | str,
    topology: Topology | None = None,
    allow_input_writes: bool = False,
) -> CustomLaunch:
    """Verify a native call's byte window, provenance and per-rank storage."""
    if not isinstance(program, RuntimeProgram):
        raise TypeError("custom launch inspection requires a RuntimeProgram")
    stats = program.stats
    if stats.collective != "custom":
        raise ValueError("custom launch inspection requires custom runtime XML")
    if stats.ranks < 2:
        raise ValueError("legacy custom launches require at least two ranks")
    dtype = DType(dtype)
    element_bytes = _element_bytes(dtype, None)
    query = CatalogQuery(
        "custom",
        stats.ranks,
        count,
        element_bytes,
        request=request,
        dtype=dtype,
        topology=topology,
        allow_input_writes=allow_input_writes,
    )
    if query.count >= 1 << 31:
        raise ValueError("custom call count exceeds the native signed integer range")
    width, _ = _check_program_query(program, query)
    chunk_bytes = width * element_bytes
    aligned = _program_for_message(program, chunk_bytes)
    validate_runtime_program(aligned, request=request)
    written = _written_input_chunks(aligned)
    reserved = _registration_scratch_bytes(stats, f"program {stats.name!r}")
    # The native pointer checker inspects both pointers on all custom ranks.
    ranks = tuple(
        CustomLaunchRank(
            rank,
            input_chunks * width,
            output_chunks * width,
            max(element_bytes, input_chunks * chunk_bytes),
            max(element_bytes, output_chunks * chunk_bytes),
            slots * chunk_bytes,
            allocation,
            written[rank],
        )
        for rank, (input_chunks, output_chunks, slots, allocation) in enumerate(
            zip(
                stats.input_chunks,
                stats.output_chunks,
                stats.scratch_chunks,
                reserved,
                strict=True,
            )
        )
    )
    return CustomLaunch(
        stats.name,
        query.count,
        dtype,
        query.message_bytes,
        stats.protocol,
        width,
        ranks,
    )
