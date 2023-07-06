# Licensed under the MIT License.

"""Pack asymmetric collective buffers for the uniform custom XML interface."""

from dataclasses import dataclass, field, replace
from itertools import chain

from .catalog import CatalogQuery
from .check import _execute, validate
from .io import _record, custom_collective_document, read_custom_collective
from .message import (
    DEFAULT_MESSAGE_WORK_ITEMS,
    RuntimeMessageResult,
    _scalar_origins,
    _sum_chunks,
    replay_runtime_message,
)
from .model import CustomRequest, Plan, Reduce, Slot, Transfer, _integer
from .runtime_reader import RuntimeProgram, _input_rows
from .runtime_xml import _MAX_BUFFER_CHUNKS, _MAX_RANKS
from .scalars import DType, _Arithmetic, _element_bytes

PADDING_FORMAT = "msccl.padding/v2"
MAX_PADDED_LAYOUT_ITEMS = 100_000


@dataclass(frozen=True, slots=True)
class PaddedLayout:
    """Original prefixes and a common physical input/output width."""

    logical_request: CustomRequest
    buffer_chunks: int = field(init=False)
    padded_request: CustomRequest = field(init=False)
    _work_items: int = field(init=False, repr=False)

    def __post_init__(self):
        if not isinstance(self.logical_request, CustomRequest):
            raise TypeError("padding requires a CustomRequest")
        counts = self.logical_request.input_counts
        outputs = self.logical_request.output_sources
        width = max(max(counts), max(map(len, outputs)))
        if len(counts) > _MAX_RANKS or width > _MAX_BUFFER_CHUNKS:
            raise ValueError(
                f"padded layout exceeds the runtime limit of {_MAX_RANKS} ranks "
                f"or {_MAX_BUFFER_CHUNKS} chunks per buffer"
            )
        tails = sum(width - len(row) for row in outputs)
        items = len(counts) * (1 + 2 * width) + tails
        items += sum(len(origins) for row in outputs for origins in row)
        if items > MAX_PADDED_LAYOUT_ITEMS:
            raise ValueError(
                f"padded layout exceeds {MAX_PADDED_LAYOUT_ITEMS} work items"
            )
        # Same-offset local copies make each discarded tail contiguous.
        rows = tuple(
            row + tuple((Slot(rank, offset),) for offset in range(len(row), width))
            for rank, row in enumerate(outputs)
        )
        object.__setattr__(self, "buffer_chunks", width)
        object.__setattr__(
            self, "padded_request", CustomRequest((width,) * len(counts), rows)
        )
        object.__setattr__(self, "_work_items", items)

    @property
    def ranks(self) -> int:
        return len(self.logical_request.input_counts)

    @property
    def host_only(self) -> bool:
        return self.ranks == 1


@dataclass(frozen=True, slots=True)
class PaddedPlan:
    """A validated uniform-buffer plan and its host packing contract."""

    plan: Plan
    layout: PaddedLayout


def padded_layout_document(layout: PaddedLayout) -> dict:
    return {
        "format": PADDING_FORMAT,
        "buffer_chunks": layout.buffer_chunks,
        "logical_request": custom_collective_document(layout.logical_request),
    }


def read_padded_layout(document) -> PaddedLayout:
    fields = _record(
        document, "padded layout", ("format", "buffer_chunks", "logical_request")
    )
    if fields["format"] != PADDING_FORMAT:
        raise ValueError(f"expected padded layout format {PADDING_FORMAT}")
    layout = PaddedLayout(read_custom_collective(fields["logical_request"]))
    _integer(fields["buffer_chunks"], "padded buffer chunk count", 1)
    if layout.buffer_chunks != fields["buffer_chunks"]:
        raise ValueError("padded buffer chunk count does not match the logical request")
    return layout


def _plan_work(plan):
    return len(plan.rounds) + sum(
        2 if isinstance(operation, Transfer) else 1 + len(operation.sources)
        for round_ in plan.rounds
        for operation in round_
    )


def _check_work(work, maximum):
    _integer(maximum, "padding work item budget", 1)
    if work > maximum:
        raise ValueError(f"padding exceeds the budget of {maximum} work items")


def pad_custom_plan(
    plan: Plan, *, max_work_items: int = DEFAULT_MESSAGE_WORK_ITEMS
) -> PaddedPlan:
    """Add local buffer tails while preserving every directed transfer and round."""
    if not isinstance(plan, Plan):
        raise TypeError("padding requires a Plan")
    if not isinstance(plan.request, CustomRequest):
        raise TypeError("padding requires a Plan with a CustomRequest")
    layout = PaddedLayout(plan.request)
    _check_work(layout._work_items + _plan_work(plan), max_work_items)
    validate(plan)
    original = plan.request.input_counts
    width = layout.buffer_chunks

    def remap(slot):
        count = original[slot.rank]
        if slot.index < count:
            return slot
        return Slot(slot.rank, slot.index + width - count)

    rounds = tuple(
        tuple(
            Transfer(remap(op.source), remap(op.target))
            if isinstance(op, Transfer)
            else Reduce(tuple(remap(slot) for slot in op.sources), remap(op.target))
            for op in round_
        )
        for round_ in plan.rounds
    )
    outputs = tuple(
        tuple(remap(Slot(rank, index)).index for index in row)
        + tuple(range(len(row), width))
        for rank, row in enumerate(plan.outputs)
    )
    padded = Plan(plan.topology, layout.padded_request, rounds, outputs)
    validate(padded)
    return PaddedPlan(padded, layout)


def _aligned_count(layout, elements_per_chunk, max_work_items):
    if not isinstance(layout, PaddedLayout):
        raise TypeError("host packing requires a PaddedLayout")
    _integer(elements_per_chunk, "elements per chunk", 1)
    count = layout.buffer_chunks * elements_per_chunk
    _check_work(layout.ranks * count, max_work_items)
    return count


def pack_padded_inputs(
    layout: PaddedLayout,
    inputs,
    *,
    elements_per_chunk: int = 1,
    max_work_items: int = DEFAULT_MESSAGE_WORK_ITEMS,
) -> tuple[tuple[int | float, ...], ...]:
    """Append zero-filled complete chunks to each logical input buffer."""
    count = _aligned_count(layout, elements_per_chunk, max_work_items)
    expected = tuple(
        item * elements_per_chunk for item in layout.logical_request.input_counts
    )
    rows = _input_rows(inputs, expected)
    return tuple(row + (0,) * (count - len(row)) for row in rows)


def _logical_outputs(layout, rows, width):
    return tuple(
        row[: len(sources) * width]
        for row, sources in zip(
            rows, layout.logical_request.output_sources, strict=True
        )
    )


def unpack_padded_outputs(
    layout: PaddedLayout,
    outputs,
    *,
    elements_per_chunk: int = 1,
    max_work_items: int = DEFAULT_MESSAGE_WORK_ITEMS,
) -> tuple[tuple[int | float, ...], ...]:
    """Return each rank's logical output prefix in its declared order."""
    count = _aligned_count(layout, elements_per_chunk, max_work_items)
    rows = _input_rows(outputs, (count,) * layout.ranks)
    return _logical_outputs(layout, rows, elements_per_chunk)


def _replay_host(layout, plan, packed, width, bytes_, max_work_items, dtype):
    if not isinstance(plan, Plan) or plan.request != layout.padded_request:
        raise ValueError("single-rank padded replay requires its uniform-buffer Plan")
    _check_work(width * (layout._work_items + _plan_work(plan)), max_work_items)
    validate(plan)
    arithmetic = _Arithmetic(dtype) if dtype is not None else None
    row = (packed if arithmetic is None else arithmetic.prepare(packed))[0]
    initial = {
        Slot(0, chunk): row[chunk * width : (chunk + 1) * width]
        for chunk in range(layout.buffer_chunks)
    }
    combine = _sum_chunks if arithmetic is None else arithmetic.sum_chunks
    results, _ = _execute(plan, initial, combine)
    values = tuple(tuple(chain.from_iterable(result)) for result in results)
    origins = _scalar_origins(layout.padded_request.output_sources, width)
    return RuntimeMessageResult(values, origins, width, bytes_, "host", None)


def replay_padded_message(
    layout: PaddedLayout,
    source: RuntimeProgram | Plan,
    inputs,
    *,
    elements_per_chunk: int = 1,
    element_bytes: int | None = None,
    dtype: DType | str | None = None,
    max_work_items: int = DEFAULT_MESSAGE_WORK_ITEMS,
) -> RuntimeMessageResult:
    """Replay a packed message and return logical outputs and scalar origins.

    Multi-rank replay uses the exported XML. One rank uses its padded Plan
    on the host because the pinned runtime bypasses the custom interpreter.
    The reported message bytes refer to the physical per-rank buffer. A dtype
    applies the same fixed-width CPU arithmetic to either execution path.
    """
    count = _aligned_count(layout, elements_per_chunk, max_work_items)
    query = CatalogQuery(
        "custom",
        layout.ranks,
        count,
        _element_bytes(dtype, element_bytes),
        request=layout.padded_request,
    )
    packed = pack_padded_inputs(
        layout,
        inputs,
        elements_per_chunk=elements_per_chunk,
        max_work_items=max_work_items,
    )
    if layout.host_only:
        result = _replay_host(
            layout,
            source,
            packed,
            elements_per_chunk,
            query.message_bytes,
            max_work_items,
            dtype,
        )
    else:
        if not isinstance(source, RuntimeProgram):
            raise ValueError("multi-rank padded replay requires a parsed XML program")
        result = replay_runtime_message(
            source, query, packed, dtype=dtype, max_work_items=max_work_items
        )
    return replace(
        result,
        values=_logical_outputs(layout, result.values, elements_per_chunk),
        origins=_logical_outputs(layout, result.origins, elements_per_chunk),
    )


simulate_padded_message = replay_padded_message
