# Licensed under the MIT License.

"""Move plans and scalar buffers between named fabric layouts."""

from dataclasses import dataclass, field, replace

from .fabric_topology import ComposedFabric, _rank_index
from .isomorphism import (
    _permute_peers,
    _rank_mapping,
    relabel_topology,
    transplant_plan,
)
from .message import RuntimeMessageResult
from .model import Collective, Plan, Request, Slot, _integer
from .replan import DEFAULT_MAX_EXTRA_TRANSFERS, ReplanResult, replan_collective
from .replay import PlanReplayResult
from .runtime_reader import _input_rows

_PEER_INPUTS = {Collective.ALLTOALL, Collective.REDUCE_SCATTER}
_PEER_OUTPUTS = {Collective.ALLTOALL, Collective.ALLGATHER}


def _reorder_segments(row, span, order):
    if span is None:
        return row
    return tuple(
        element for prior in order for element in row[prior * span : (prior + 1) * span]
    )


@dataclass(frozen=True, slots=True)
class FabricReplay:
    """CPU values and input origins restored to the source fabric's order."""

    values: tuple[tuple[int | float, ...], ...]
    origins: tuple[tuple[tuple[Slot, ...], ...], ...]
    elements_per_chunk: int


@dataclass(frozen=True, slots=True)
class FabricPlanMigration:
    """A checked destination plan and its two-way rank mapping."""

    plan: Plan
    source_to_target: tuple[int, ...]
    target_to_source: tuple[int, ...] = field(init=False)

    def __post_init__(self):
        if not isinstance(self.plan, Plan):
            raise TypeError("fabric migration requires a Plan")
        mapping = _rank_mapping(self.source_to_target, self.plan.topology.ranks)
        inverse = [0] * len(mapping)
        for source, target in enumerate(mapping):
            inverse[target] = source
        object.__setattr__(self, "source_to_target", mapping)
        object.__setattr__(self, "target_to_source", tuple(inverse))

    def pack_inputs(self, values, *, elements_per_chunk: int = 1):
        """Pack source-rank flat buffers in destination rank and peer order."""
        _integer(elements_per_chunk, "elements per chunk", 1)
        request = self.plan.request
        ranks = self.plan.topology.ranks
        counts = tuple(
            request.input_count(ranks, target) * elements_per_chunk
            for target in self.source_to_target
        )
        rows = _input_rows(values, counts)
        span = (
            request.chunks * elements_per_chunk
            if isinstance(request, Request) and request.collective in _PEER_INPUTS
            else None
        )
        return tuple(
            _reorder_segments(rows[source], span, self.target_to_source)
            for source in self.target_to_source
        )

    def restore_replay(
        self, result: PlanReplayResult | RuntimeMessageResult
    ) -> FabricReplay:
        """Return scalar values and original input positions in source order."""
        if not isinstance(result, (PlanReplayResult, RuntimeMessageResult)):
            raise TypeError("fabric migration requires a Plan or runtime replay result")
        ranks = self.plan.topology.ranks
        expected = tuple(map(len, self.plan.outputs))
        if len(result.values) != ranks or len(result.origins) != ranks:
            raise ValueError(
                "replay result rank count differs from the destination plan"
            )
        # The XML can divide the same message into different physical chunks.
        # Infer the scalar width from the logical Plan outputs.
        first = next((rank for rank, count in enumerate(expected) if count), None)
        if first is None:
            raise ValueError("destination plan must have at least one output")
        width = len(result.values[first]) // expected[first]
        if width < 1 or any(
            len(values) != chunks * width or len(origins) != len(values)
            for values, origins, chunks in zip(
                result.values, result.origins, expected, strict=True
            )
        ):
            raise ValueError(
                "replay outputs do not match the destination plan's buffer shape"
            )

        request = self.plan.request
        input_span = output_span = None
        if isinstance(request, Request):
            if request.collective in _PEER_INPUTS:
                input_span = request.chunks * width
            if request.collective in _PEER_OUTPUTS:
                output_span = request.chunks * width
        inputs = tuple(
            request.input_count(ranks, rank) * width for rank in range(ranks)
        )

        def restore_origin(origin):
            if (
                not isinstance(origin, Slot)
                or origin.rank >= ranks
                or origin.index >= inputs[origin.rank]
            ):
                raise ValueError(
                    "replay origin is outside the destination input buffers"
                )
            index = (
                origin.index
                if input_span is None
                else _permute_peers(origin.index, input_span, self.target_to_source)
            )
            return Slot(self.target_to_source[origin.rank], index)

        values = tuple(
            _reorder_segments(result.values[rank], output_span, self.source_to_target)
            for rank in self.source_to_target
        )
        origins = tuple(
            tuple(
                tuple(sorted(map(restore_origin, contributors)))
                for contributors in _reorder_segments(
                    result.origins[rank], output_span, self.source_to_target
                )
            )
            for rank in self.source_to_target
        )
        return FabricReplay(values, origins, width)


def _fabric_rank_mapping(plan, source, target):
    old_ranks, new_ranks = _rank_index(source), _rank_index(target)
    if old_ranks.keys() != new_ranks.keys():
        raise ValueError(
            "source and destination fabrics must contain the same device locations"
        )
    if not isinstance(plan, Plan) or plan.topology != source.topology:
        raise ValueError("source fabric must describe the plan's topology")
    return tuple(new_ranks[location] for location in source.locations)


def migrate_fabric_plan(
    plan: Plan, source: ComposedFabric, target: ComposedFabric
) -> FabricPlanMigration:
    """Transplant a plan using device identity and verify the destination topology."""
    mapping = _fabric_rank_mapping(plan, source, target)
    return FabricPlanMigration(transplant_plan(plan, target.topology, mapping), mapping)


def repair_fabric_plan(
    plan: Plan,
    source: ComposedFabric,
    target: ComposedFabric,
    *,
    max_extra_transfers: int = DEFAULT_MAX_EXTRA_TRANSFERS,
    max_rounds: int | None = None,
    exact_suffix: bool = False,
    timeout_ms: int | None = None,
) -> ReplanResult:
    """Rerank the devices, then repair the plan on the changed destination links."""
    mapping = _fabric_rank_mapping(plan, source, target)
    reordered = mapping != tuple(range(source.topology.ranks))
    original = plan
    if reordered:
        original = transplant_plan(
            plan, relabel_topology(source.topology, mapping), mapping
        )
    result = replan_collective(
        original,
        target.topology,
        max_extra_transfers=max_extra_transfers,
        max_rounds=max_rounds,
        exact_suffix=exact_suffix,
        timeout_ms=timeout_ms,
    )
    mode = "relabeled" if reordered and result.mode == "unchanged" else result.mode
    return replace(result, mode=mode, rank_mapping=mapping)
