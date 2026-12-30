# Licensed under the MIT License.

"""Replay aligned runtime messages as contiguous host scalar chunks."""

from dataclasses import dataclass, replace

from .catalog import CatalogQuery, RuntimeCatalog
from .check import _numeric_sum
from .model import Slot, _integer
from .runtime_protocol import RuntimeProtocol, _primitive_chunk_limit
from .runtime_reader import (
    RuntimeProgram,
    _check_contract,
    _execute_chunks,
    _input_rows,
    _program_for_message,
    _verify_output_budget,
)
from .scalars import DType, _Arithmetic

DEFAULT_MESSAGE_WORK_ITEMS = 1_000_000


@dataclass(frozen=True, slots=True)
class RuntimeMessageResult:
    """Values and logical input scalar origins in rank and flat offset order."""

    values: tuple[tuple[int | float, ...], ...]
    origins: tuple[tuple[tuple[Slot, ...], ...], ...]
    elements_per_chunk: int
    message_bytes: int
    program_name: str
    catalog_id: str | None
    grid_iterations: int | None = None
    primitive_chunk_limit: int | None = None


def _check_topology(stats, topology):
    links = {(link.source, link.target) for link in topology.links}
    missing = sorted({(src, dst) for _, src, dst, _ in stats.traffic} - links)
    if missing:
        pairs = ", ".join(f"{src}->{dst}" for src, dst in missing)
        raise ValueError(f"required directed links are missing: {pairs}")


def _check_program_query(program, query):
    stats = program.stats
    if stats.collective != query.collective or stats.ranks != query.ranks:
        raise ValueError(
            "runtime program collective and rank count must match the message"
        )
    if stats.inplace != query.inplace:
        raise ValueError("runtime program layout does not match the message")
    if stats.mutates_inputs and not query.allow_input_writes:
        raise ValueError("runtime program writes to its separate input buffer")
    if query.protocol is not None and stats.protocol is not query.protocol:
        raise ValueError("runtime program protocol does not match the message")
    if query.collective == "alltoall" and query.inplace:
        raise ValueError("in-place alltoall is unavailable in the pinned runtime")
    if not stats.min_bytes <= query.message_bytes < stats.max_bytes:
        raise ValueError("message bytes are outside the runtime XML byte window")
    if query.message_bytes >= stats.supported_max_bytes:
        raise ValueError("message exceeds the protocol's grid iteration limit")
    width, remainder = divmod(query.total_elements, stats.chunks_per_loop)
    if remainder:
        raise ValueError(
            "message total elements do not divide evenly into runtime chunks"
        )
    if query.topology is not None:
        _check_topology(stats, query.topology)
    _check_contract(stats, query.request)
    step_bytes = stats.protocol.data_bytes_per_step
    grid_width = (
        width if step_bytes is None else min(width, step_bytes // query.element_bytes)
    )
    return width, grid_width


def _sum_chunks(chunks):
    return tuple(_numeric_sum(pair) for pair in zip(*chunks, strict=True))


def _scalar_origins(chunk_origins, width):
    if width == 1:
        return tuple(
            tuple(tuple(chunk) for chunk in row)
            for row in chunk_origins
        )
    return tuple(
        tuple(
            tuple(Slot(source.rank, source.index * width + lane) for source in chunk)
            for chunk in row
            for lane in range(width)
        )
        for row in chunk_origins
    )


def replay_runtime_message(
    source: RuntimeProgram | RuntimeCatalog,
    query: CatalogQuery,
    inputs,
    *,
    dtype: DType | str | None = None,
    max_work_items: int = DEFAULT_MESSAGE_WORK_ITEMS,
) -> RuntimeMessageResult:
    """Replay one aligned message and validate its XML dependency graph once.

    The query uses the pinned runtime's per-call count and element byte width.
    Scalar input rows are contiguous logical buffers for each rank. Every XML
    chunk holds the same number of adjacent scalars. LL and LL128 replay the
    interpreter's variable-size terminal slice at the full logical chunk
    stride. In-place programs are replayed with internal aliasing.

    Arithmetic follows the runtime reader's reduction order. An optional
    dtype selects fixed-width CPU arithmetic and eligibility for catalog
    entries. The query may carry the same datatype. The element width
    determines buffer sizes, byte windows, and protocol grid boundaries.
    Device arithmetic follows the runtime datatype and hardware.
    """
    if not isinstance(query, CatalogQuery):
        raise ValueError("message replay requires a CatalogQuery")
    _integer(max_work_items, "message work item budget", 1)
    if dtype is not None:
        dtype = DType(dtype)
        if query.dtype is None:
            query = replace(query, dtype=dtype)
        elif query.dtype is not dtype:
            raise ValueError("runtime replay datatype differs from the query datatype")
    arithmetic = _Arithmetic(query.dtype) if query.dtype is not None else None
    catalog_id = None
    if isinstance(source, RuntimeCatalog):
        entry = source.select(query)
        if entry is None:
            raise ValueError("no catalog program is compatible with the message")
        catalog_id = entry.id
        program = entry.program
    elif isinstance(source, RuntimeProgram):
        program = source
    else:
        raise ValueError("message replay requires a RuntimeProgram or RuntimeCatalog")

    width, grid_width = _check_program_query(program, query)
    stats = program.stats
    origin_terms = _verify_output_budget(stats, query.request)
    work = width * (
        len(program._actions)
        + sum(stats.input_chunks)
        + sum(stats.output_chunks)
        + origin_terms
    )
    if work > max_work_items:
        raise ValueError(
            f"message replay exceeds the budget of {max_work_items} work items"
        )

    scalar_rows = _input_rows(
        inputs, tuple(count * width for count in stats.input_chunks)
    )
    if arithmetic is not None:
        scalar_rows = arithmetic.prepare(scalar_rows)
    reduce_chunks = _sum_chunks if arithmetic is None else arithmetic.sum_chunks
    chunk_bytes = width * query.element_bytes
    program = _program_for_message(program, chunk_bytes)
    output_rows = [[None] * (count * width) for count in stats.output_chunks]
    for offset in range(0, width, grid_width):
        extent = min(grid_width, width - offset)
        # Each primitive accesses offset + chunk_index * width. The same
        # verified peer order applies in every iteration. Beyond one grid,
        # both endpoints have the same tail and the subgroup limit is one.
        chunk_rows = tuple(
            tuple(
                row[start : start + extent] for start in range(offset, len(row), width)
            )
            for row in scalar_rows
        )
        chunk_values, chunk_origins = _execute_chunks(
            program, chunk_rows, query.request, reduce_chunks
        )
        for output, chunks in zip(output_rows, chunk_values, strict=True):
            for index, chunk in enumerate(chunks):
                start = index * width + offset
                output[start : start + extent] = chunk
    values = tuple(tuple(row) for row in output_rows)
    origins = _scalar_origins(chunk_origins, width)
    return RuntimeMessageResult(
        values,
        origins,
        width,
        query.message_bytes,
        stats.name,
        catalog_id,
        None
        if stats.protocol is RuntimeProtocol.SIMPLE
        else (width + grid_width - 1) // grid_width,
        None
        if stats.protocol is RuntimeProtocol.SIMPLE
        else _primitive_chunk_limit(stats.protocol, chunk_bytes),
    )
