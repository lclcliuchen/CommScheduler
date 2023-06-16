# Licensed under the MIT License.

"""Move plans and scalar buffers between named fabric layouts."""

from collections.abc import Iterable
from dataclasses import dataclass, field, replace

from .fabric_topology import ComposedFabric, RankLocation, _rank_index
from .isomorphism import (
    _permute_peers,
    _rank_mapping,
    relabel_topology,
    transplant_plan,
)
from .message import RuntimeMessageResult
from .model import Collective, Plan, Request, Slot, _integer
from .provenance import output_rows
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
        request = self.plan.request
        expected_origins = output_rows(self.plan.topology, request)
        expected = tuple(map(len, expected_origins))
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

        def restore_row(rank):
            origins = []
            for chunk, contributors in enumerate(expected_origins[rank]):
                expected_bases = tuple(
                    sorted(
                        restore_origin(Slot(slot.rank, slot.index * width))
                        for slot in contributors
                    )
                )
                for lane in range(width):
                    offset = chunk * width + lane
                    observed = tuple(
                        sorted(map(restore_origin, result.origins[rank][offset]))
                    )
                    if len(observed) != len(expected_bases) or any(
                        value.rank != base.rank or value.index != base.index + lane
                        for value, base in zip(observed, expected_bases, strict=True)
                    ):
                        raise ValueError(
                            f"replay contributors differ from the destination plan at rank {rank} scalar {offset}"
                        )
                    origins.append(observed)
            return _reorder_segments(tuple(origins), output_span, self.source_to_target)

        values = tuple(
            _reorder_segments(result.values[rank], output_span, self.source_to_target)
            for rank in self.source_to_target
        )
        origins = tuple(restore_row(rank) for rank in self.source_to_target)
        return FabricReplay(values, origins, width)


def _fabric_device_mapping(source, target, replacements):
    old_ranks, new_ranks = _rank_index(source), _rank_index(target)
    removed = old_ranks.keys() - new_ranks.keys()
    added = new_ranks.keys() - old_ranks.keys()
    assigned, claimed = {}, set()
    for pair in replacements:
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or any(not isinstance(location, RankLocation) for location in pair)
        ):
            raise TypeError("each fabric replacement requires two RankLocation records")
        departed, spare = pair
        if departed not in removed:
            raise ValueError("replacement source must name a departed fabric device")
        if spare not in added:
            raise ValueError("replacement destination must name an added fabric device")
        if departed in assigned or spare in claimed:
            raise ValueError("fabric replacements must use each device only once")
        assigned[departed] = spare
        claimed.add(spare)
    if not assigned and (removed or added):
        raise ValueError(
            "source and destination fabrics must contain the same device locations"
        )
    if assigned.keys() != removed or claimed != added:
        raise ValueError(
            "fabric replacements must cover all departed and added devices"
        )
    return tuple(
        new_ranks[assigned.get(location, location)] for location in source.locations
    )


def _fabric_rank_mapping(plan, source, target, replacements):
    mapping = _fabric_device_mapping(source, target, replacements)
    if not isinstance(plan, Plan) or plan.topology != source.topology:
        raise ValueError("source fabric must describe the plan's topology")
    return mapping


def migrate_fabric_plan(
    plan: Plan,
    source: ComposedFabric,
    target: ComposedFabric,
    *,
    replacements: Iterable[tuple[RankLocation, RankLocation]] = (),
) -> FabricPlanMigration:
    """Transplant a plan by physical identity and explicitly declared replacements."""
    mapping = _fabric_rank_mapping(plan, source, target, replacements)
    return FabricPlanMigration(transplant_plan(plan, target.topology, mapping), mapping)


def repair_fabric_plan(
    plan: Plan,
    source: ComposedFabric,
    target: ComposedFabric,
    *,
    replacements: Iterable[tuple[RankLocation, RankLocation]] = (),
    max_extra_transfers: int = DEFAULT_MAX_EXTRA_TRANSFERS,
    max_rounds: int | None = None,
    exact_suffix: bool = False,
    preserve_rounds: int | None = None,
    fit_prefix: bool = False,
    timeout_ms: int | None = None,
) -> ReplanResult:
    """Rerank surviving devices and declared spares, then repair the destination plan."""
    mapping = _fabric_rank_mapping(plan, source, target, replacements)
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
        preserve_rounds=preserve_rounds,
        fit_prefix=fit_prefix,
        timeout_ms=timeout_ms,
    )
    mode = "relabeled" if reordered and result.mode == "unchanged" else result.mode
    return replace(result, mode=mode, rank_mapping=mapping)
