# Licensed under the MIT License.

"""Replay aligned runtime messages as contiguous host scalar chunks."""

from dataclasses import dataclass
from itertools import chain

from .catalog import CatalogQuery, RuntimeCatalog
from .check import _numeric_sum
from .model import Slot, _integer
from .runtime_protocol import _single_grid_upper
from .runtime_reader import (
    RuntimeProgram,
    _check_contract,
    _execute_chunks,
    _input_rows,
    _verify_output_budget,
)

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


def _check_program_query(program, query):
    stats = program.stats
    if stats.collective != query.collective or stats.ranks != query.ranks:
        raise ValueError(
            "runtime program collective and rank count must match the message"
        )
    if stats.inplace != query.inplace:
        raise ValueError("runtime program layout does not match the message")
    if query.protocol is not None and stats.protocol is not query.protocol:
        raise ValueError("runtime program protocol does not match the message")
    if query.collective == "alltoall" and query.inplace:
        raise ValueError("in-place alltoall is unavailable in the pinned runtime")
    if not stats.min_bytes <= query.message_bytes < stats.max_bytes:
        raise ValueError("message bytes are outside the runtime XML byte window")
    if query.message_bytes >= _single_grid_upper(
        stats.protocol, stats.chunks_per_loop, stats.max_bytes
    ):
        raise ValueError("message exceeds the protocol's single-grid payload limit")
    width, remainder = divmod(query.total_elements, stats.chunks_per_loop)
    if remainder:
        raise ValueError(
            "message total elements do not divide evenly into runtime chunks"
        )
    if query.topology is not None:
        links = {(link.source, link.target) for link in query.topology.links}
        missing = sorted({(src, dst) for _, src, dst, _ in stats.traffic} - links)
        if missing:
            pairs = ", ".join(f"{src}->{dst}" for src, dst in missing)
            raise ValueError(f"required directed links are missing: {pairs}")
    _check_contract(stats, query.request)
    return width


def _sum_chunks(chunks):
    return tuple(_numeric_sum(pair) for pair in zip(*chunks, strict=True))


def simulate_runtime_message(
    source: RuntimeProgram | RuntimeCatalog,
    query: CatalogQuery,
    inputs,
    *,
    max_work_items: int = DEFAULT_MESSAGE_WORK_ITEMS,
) -> RuntimeMessageResult:
    """Replay one aligned message and validate its XML dependency graph once.

    The query uses the pinned runtime's per-call count and element byte width.
    Scalar input rows are contiguous logical buffers for each rank. Every XML
    chunk holds the same number of adjacent scalars. In-place programs are
    replayed with internal aliasing and return fresh results to the caller.

    Arithmetic uses finite Python numbers and preserves the runtime reader's
    reduction order. Element byte width affects shape and selection, not
    arithmetic precision, device rounding or integer overflow.
    """
    if not isinstance(query, CatalogQuery):
        raise ValueError("message replay requires a CatalogQuery")
    _integer(max_work_items, "message work item budget", 1)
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

    width = _check_program_query(program, query)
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
    chunk_rows = tuple(
        tuple(row[index : index + width] for index in range(0, len(row), width))
        for row in scalar_rows
    )
    chunk_values, chunk_origins = _execute_chunks(
        program, chunk_rows, query.request, _sum_chunks
    )
    values = tuple(tuple(chain.from_iterable(row)) for row in chunk_values)
    origins = tuple(
        tuple(
            tuple(Slot(source.rank, source.index * width + lane) for source in chunk)
            for chunk in row
            for lane in range(width)
        )
        for row in chunk_origins
    )
    return RuntimeMessageResult(
        values, origins, width, query.message_bytes, stats.name, catalog_id
    )
