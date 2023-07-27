# Licensed under the MIT License.

"""Preflight an MSCCL stock call against verified native XML."""

from dataclasses import dataclass

from .catalog import CatalogQuery
from .catalog_memory import _registration_scratch_bytes
from .message import _check_program_query
from .runtime_protocol import RuntimeProtocol, _primitive_chunk_limit
from .runtime_reader import (
    RuntimeProgram,
    _program_for_message,
    _written_input_chunks,
    validate_runtime_program,
)
from .scalars import DType

_STOCK_CALLS = {
    "allgather": "ncclAllGather",
    "allreduce": "ncclAllReduce",
    "alltoall": "ncclAllToAll",
    "reduce_scatter": "ncclReduceScatter",
}
_MAX_SELECTABLE_ELEMENTS = (1 << 31) - 1


@dataclass(frozen=True, slots=True)
class StockLaunchRank:
    """Required device allocations and pointer positions for one rank."""

    rank: int
    input_elements: int
    output_elements: int
    send_offset_bytes: int
    receive_offset_bytes: int
    allocation_bytes: tuple[int, ...]
    scratch_bytes: int
    registered_scratch_bytes: int
    threadblocks: int
    written_input_chunks: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class StockLaunch:
    """Static geometry for one call with the pinned native buffer layout."""

    name: str
    entry_point: str
    protocol: RuntimeProtocol
    channels: int
    inplace: bool
    count: int
    total_elements: int
    selection_count: int
    selection_unit: str
    dtype: DType | None
    element_bytes: int
    message_bytes: int
    elements_per_chunk: int
    grid_iterations: int | None
    primitive_chunk_limit: int | None
    by_rank: tuple[StockLaunchRank, ...]


def inspect_stock_launch(program: RuntimeProgram, query: CatalogQuery) -> StockLaunch:
    """Check native count, message and provenance limits and report storage."""
    if not isinstance(program, RuntimeProgram) or not isinstance(query, CatalogQuery):
        raise TypeError(
            "stock launch inspection requires a RuntimeProgram and CatalogQuery"
        )
    stats = program.stats
    if stats.collective not in _STOCK_CALLS or query.collective not in _STOCK_CALLS:
        raise ValueError("stock launch inspection requires a stock collective")
    if stats.ranks < 2:
        raise ValueError("legacy stock launches require at least two ranks")
    width, grid_width = _check_program_query(program, query)
    selection_unit = "bytes" if query.collective == "allgather" else "elements"
    selection_count = (
        query.message_bytes if selection_unit == "bytes" else query.total_elements
    )
    if query.collective == "alltoall":
        if stats.name == "2D":
            raise ValueError("native 2D AllToAll selects a different execution path")
    elif selection_count > _MAX_SELECTABLE_ELEMENTS:
        raise ValueError(
            f"total call {selection_unit} exceed the selector's signed integer range"
        )
    chunk_bytes = width * query.element_bytes
    aligned = _program_for_message(program, chunk_bytes)
    validate_runtime_program(aligned)
    reserved = _registration_scratch_bytes(stats, f"program {stats.name!r}")
    written = _written_input_chunks(aligned)
    by_rank = []
    for rank, layout in enumerate(aligned._layouts):
        inputs, outputs = stats.input_chunks[rank], stats.output_chunks[rank]
        send_offset = layout.input_shift * chunk_bytes if stats.inplace else 0
        receive_offset = layout.output_shift * chunk_bytes if stats.inplace else 0
        input_bytes, output_bytes = inputs * chunk_bytes, outputs * chunk_bytes
        allocations = (
            (max(send_offset + input_bytes, receive_offset + output_bytes),)
            if stats.inplace
            else (input_bytes, output_bytes)
        )
        by_rank.append(
            StockLaunchRank(
                rank,
                inputs * width,
                outputs * width,
                send_offset,
                receive_offset,
                allocations,
                stats.scratch_chunks[rank] * chunk_bytes,
                reserved[rank],
                stats.threadblocks[rank],
                written[rank],
            )
        )
    low_latency = stats.protocol is not RuntimeProtocol.SIMPLE
    return StockLaunch(
        stats.name,
        _STOCK_CALLS[stats.collective],
        stats.protocol,
        stats.channels,
        stats.inplace,
        query.count,
        query.total_elements,
        selection_count,
        selection_unit,
        query.dtype,
        query.element_bytes,
        query.message_bytes,
        width,
        (width + grid_width - 1) // grid_width if low_latency else None,
        _primitive_chunk_limit(stats.protocol, chunk_bytes) if low_latency else None,
        tuple(by_rank),
    )
