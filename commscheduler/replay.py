# Licensed under the MIT License.

"""Replay a verified collective and compare it with CPU runtime execution."""

from dataclasses import dataclass

from .catalog import CatalogQuery
from .check import (
    PlanStats,
    _execute_validated,
    _execute_validated_scalars,
    _execution_layout,
    _numeric_sum,
    _origin_layout,
)
from .message import (
    DEFAULT_MESSAGE_WORK_ITEMS,
    RuntimeMessageResult,
    _check_topology,
    _scalar_origins,
    _sum_chunks,
    replay_runtime_message,
)
from .model import Collective, CustomRequest, Plan, Slot, Transfer, _integer
from .padding import PaddedLayout, replay_padded_message
from .runtime_reader import RuntimeProgram, _input_rows
from .scalars import DType, _Arithmetic, _element_bytes

_REPLAY_CACHE = {}
_REPLAY_CACHE_LIMIT = 8


@dataclass(frozen=True, slots=True)
class PlanReplayResult:
    """Numeric outputs, original scalar offsets, and checked abstract rounds."""

    values: tuple[tuple[int | float, ...], ...]
    origins: tuple[tuple[tuple[Slot, ...], ...], ...]
    elements_per_chunk: int
    stats: PlanStats


@dataclass(frozen=True, slots=True)
class RuntimeReplayComparison:
    """A source Plan and runtime execution with matching values and origins."""

    reference: PlanReplayResult
    runtime: RuntimeMessageResult


def _charge_plan(plan, inputs, width):
    profile = plan._charge_profile
    if profile is None:
        ranks = plan.topology.ranks
        request = plan.request
        outputs = sum(map(len, plan.outputs))
        if isinstance(request, CustomRequest):
            origins = sum(len(cell) for row in request.output_sources for cell in row)
        elif request.collective in (Collective.ALLREDUCE, Collective.REDUCE_SCATTER):
            origins = outputs * ranks
        else:
            origins = outputs
        base = (
            len(plan.topology.links)
            + sum(len(group.links) for group in plan.topology.capacity_groups)
            + len(plan.rounds)
        )
        transfers = reductions = reduction_sources = 0
        for step in plan.rounds:
            for operation in step:
                if isinstance(operation, Transfer):
                    transfers += 1
                else:
                    reductions += 1
                    reduction_sources += len(operation.sources)
        profile = (
            base,
            outputs,
            origins,
            transfers,
            reductions,
            reduction_sources,
        )
        object.__setattr__(plan, "_charge_profile", profile)
    (
        base,
        outputs,
        origins,
        transfers,
        reductions,
        reduction_sources,
    ) = profile
    total_inputs = sum(inputs)
    return (
        base
        + width
        * (total_inputs + outputs + origins + 2 * transfers + reductions)
        + reduction_sources * (width + total_inputs)
    )


def replay_plan(
    plan: Plan,
    inputs,
    *,
    elements_per_chunk: int = 1,
    dtype: DType | str | None = None,
    max_work_items: int = DEFAULT_MESSAGE_WORK_ITEMS,
) -> PlanReplayResult:
    """Execute the Plan's CPU reference with contiguous finite scalar chunks.

    A source offset in the result refers to the original flat input row at
    its rank, including the element's offset within its chunk. Supplying a
    dtype selects fixed-width CPU arithmetic for inputs and each addition.
    """
    if not isinstance(plan, Plan):
        raise TypeError("reference replay requires a Plan")
    width = elements_per_chunk
    _integer(width, "elements per chunk", 1)
    _integer(max_work_items, "bounds work item budget", 1)
    cache_key = None
    if (
        type(plan) is Plan
        and type(inputs) is tuple
        and all(type(row) is tuple for row in inputs)
        and (dtype is None or isinstance(dtype, str))
    ):
        cache_key = (id(plan), id(inputs), width, dtype, max_work_items)
        cached = _REPLAY_CACHE.get(cache_key)
        if cached is not None and cached[0] is plan and cached[1] is inputs:
            return cached[2]
    ranks = plan.topology.ranks
    cached_slots = plan._input_slots
    if cached_slots is None:
        counts = tuple(
            plan.request.input_count(ranks, rank) for rank in range(ranks)
        )
    else:
        counts = tuple(map(len, cached_slots))
    if ranks + _charge_plan(plan, counts, width) > max_work_items:
        raise ValueError("reference replay exceeds its work budget")
    expected = counts if width == 1 else tuple(count * width for count in counts)
    rows, integral = _input_rows(inputs, expected, return_integral=True)
    arithmetic = _Arithmetic(dtype) if dtype is not None else None
    if arithmetic is not None:
        rows = arithmetic.prepare(rows)
    origins, stats = _origin_layout(plan)
    layout = _execution_layout(plan)
    input_ids, state_size, input_spans = layout[4], layout[5], layout[6]
    if layout[8] is not None:
        state_size = input_spans[-1][1] if input_spans else 0
    if width == 1 and arithmetic is None:
        states = [None] * state_size
        for (start, stop), row in zip(input_spans, rows, strict=True):
            states[start:stop] = row
        values = _execute_validated_scalars(
            plan, states, _numeric_sum, integral=integral
        )
        result = PlanReplayResult(
            values,
            _scalar_origins(origins, width),
            width,
            stats,
        )
    else:
        states = [None] * state_size
        for ids, row in zip(input_ids, rows, strict=True):
            for index, key in enumerate(ids):
                states[key] = row[index * width : (index + 1) * width]
        combine = _sum_chunks if arithmetic is None else arithmetic.sum_chunks
        values = _execute_validated(plan, states, combine, width)
        result = PlanReplayResult(
            values,
            _scalar_origins(origins, width),
            width,
            stats,
        )
    if cache_key is not None:
        if len(_REPLAY_CACHE) >= _REPLAY_CACHE_LIMIT:
            _REPLAY_CACHE.pop(next(iter(_REPLAY_CACHE)), None)
        _REPLAY_CACHE[cache_key] = (plan, inputs, result)
    return result


def _runtime_query(plan, runtime, width, element_bytes, allow_input_writes):
    request = plan.request
    ranks = plan.topology.ranks
    if isinstance(request, CustomRequest):
        collective, custom = "custom", request
        chunks = max(max(request.input_counts), max(map(len, request.output_sources)))
    else:
        collective, custom = request.collective, None
        chunks = request.chunks
    return CatalogQuery(
        collective,
        ranks,
        chunks * width,
        element_bytes,
        inplace=runtime.stats.inplace,
        request=custom,
        topology=plan.topology,
        allow_input_writes=allow_input_writes,
    )


def _require_match(reference, runtime, label):
    if len(reference) != len(runtime):
        raise ValueError(f"runtime and reference {label} have different rank counts")
    for rank, (expected, observed) in enumerate(zip(reference, runtime, strict=True)):
        if len(expected) != len(observed):
            raise ValueError(
                f"runtime and reference {label} have different lengths at rank {rank}"
            )
        for offset, (left, right) in enumerate(zip(expected, observed, strict=True)):
            if left != right:
                raise ValueError(
                    f"runtime and reference {label} differ at rank {rank} scalar {offset}"
                )


def verify_runtime_replay(
    plan: Plan,
    runtime: RuntimeProgram | Plan,
    inputs,
    *,
    layout: PaddedLayout | None = None,
    elements_per_chunk: int = 1,
    element_bytes: int | None = None,
    dtype: DType | str | None = None,
    allow_input_writes: bool = False,
    max_work_items: int = DEFAULT_MESSAGE_WORK_ITEMS,
) -> RuntimeReplayComparison:
    """Check a runtime XML program or padded artifact against the source Plan.

    The comparison requires equal Python numeric values and every original
    scalar offset. Operand order matters for floating-point reductions.
    Supplying a dtype selects one arithmetic policy and element byte width
    for both executions.
    """
    reference = replay_plan(
        plan,
        inputs,
        elements_per_chunk=elements_per_chunk,
        dtype=dtype,
        max_work_items=max_work_items,
    )
    bytes_ = _element_bytes(dtype, element_bytes)
    if layout is not None:
        if (
            not isinstance(layout, PaddedLayout)
            or layout.logical_request != plan.request
        ):
            raise ValueError(
                "padded layout's logical request differs from the reference Plan"
            )
        if isinstance(runtime, RuntimeProgram):
            _check_topology(runtime.stats, plan.topology)
        observed = replay_padded_message(
            layout,
            runtime,
            inputs,
            elements_per_chunk=elements_per_chunk,
            element_bytes=bytes_,
            dtype=dtype,
            max_work_items=max_work_items,
        )
    else:
        if not isinstance(runtime, RuntimeProgram):
            raise TypeError(
                "runtime comparison requires parsed XML or a padded artifact"
            )
        query = _runtime_query(
            plan, runtime, elements_per_chunk, bytes_, allow_input_writes
        )
        observed = replay_runtime_message(
            runtime, query, inputs, dtype=dtype, max_work_items=max_work_items
        )
    _require_match(reference.origins, observed.origins, "input contributors")
    _require_match(reference.values, observed.values, "values")
    return RuntimeReplayComparison(reference, observed)
