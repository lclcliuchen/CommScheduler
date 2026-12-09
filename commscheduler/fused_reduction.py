# Licensed under the MIT License.

"""Verify and exchange step-synchronous receive-and-reduce traces."""

from collections import Counter
from dataclasses import dataclass

from .bounds import _Work, _WorkLimit
from .check import validate
from .hierarchy import HIERARCHY_FORMAT, RankGroup, _partition, read_hierarchy
from .io import (
    _array,
    _read_request,
    _read_slot,
    _record,
    _request_document,
    _slot_document,
    read_topology,
    topology_document,
)
from .model import Collective, Plan, Reduce, Request, Slot, Topology, Transfer, _integer

FUSED_REDUCTION_FORMAT = "commscheduler.fused-reduction/v2"
DEFAULT_FUSED_WORK_ITEMS = 250_000
_SUMS = (Collective.ALLREDUCE, Collective.REDUCE_SCATTER)


@dataclass(frozen=True, slots=True)
class ReceiveReduce:
    """Combine peer and local step-start values at a fresh receiver slot."""

    lane: int
    source: Slot
    accumulator: Slot
    target: Slot
    wire_round: int = 0

    def __post_init__(self):
        _integer(self.lane, "receive-reduce lane", 0)
        _integer(self.wire_round, "receive-reduce wire round", 0)
        if any(
            not isinstance(slot, Slot)
            for slot in (self.source, self.accumulator, self.target)
        ):
            raise TypeError("receive-reduce operands must be Slot records")
        if (
            self.source.rank == self.target.rank
            or self.accumulator.rank != self.target.rank
        ):
            raise ValueError(
                "receive-reduce requires a remote source and local accumulator"
            )


@dataclass(frozen=True, slots=True)
class ReceiveCopy:
    """Publish a peer's complete result in fresh storage without adding it."""

    lane: int
    source: Slot
    target: Slot
    wire_round: int = 0

    def __post_init__(self):
        _integer(self.lane, "receive-copy lane", 0)
        _integer(self.wire_round, "receive-copy wire round", 0)
        if not isinstance(self.source, Slot) or not isinstance(self.target, Slot):
            raise TypeError("receive-copy operands must be Slot records")
        if self.source.rank == self.target.rank:
            raise ValueError("receive-copy requires a remote source")


@dataclass(frozen=True, slots=True)
class FusedReductionTrace:
    """An immutable single-accumulator protocol with explicit slot versions."""

    topology: Topology
    request: Request
    steps: tuple[tuple[ReceiveReduce | ReceiveCopy, ...], ...]
    outputs: tuple[tuple[int, ...], ...]
    hosts: tuple[RankGroup, ...] = ()
    max_fabric_transfers: int | None = None

    def __post_init__(self):
        _shape(self.topology, self.request)
        hosts = _host_layout(self.topology, self.hosts, self.max_fabric_transfers)
        steps = tuple(tuple(operations) for operations in self.steps)
        outputs = tuple(tuple(row) for row in self.outputs)
        ranks = self.topology.ranks
        if tuple(map(len, outputs)) != (self.request.output_count(ranks),) * ranks:
            raise ValueError(
                "fused reduction outputs do not match the collective shape"
            )
        for row in outputs:
            for index in row:
                _integer(index, "fused reduction output slot", 0)
        if any(
            not isinstance(op, (ReceiveCopy, ReceiveReduce))
            for step in steps
            for op in step
        ):
            raise TypeError("fused reduction steps require receive operations")
        if not hosts and any(
            isinstance(op, ReceiveCopy) for step in steps for op in step
        ):
            raise ValueError("receive-copy requires an explicit host partition")
        object.__setattr__(self, "steps", steps)
        object.__setattr__(self, "outputs", outputs)
        object.__setattr__(self, "hosts", hosts)


@dataclass(frozen=True, slots=True)
class FusedReductionStats:
    ranks: int
    steps: int
    transfers: int
    peak_link_load: int
    capacity_group_peaks: tuple[tuple[str, int], ...]
    wire_rounds: int = 0
    fabric_transfers: int | None = None


def _host_layout(topology, hosts, max_fabric_transfers):
    hosts = tuple(hosts)
    if max_fabric_transfers is not None:
        _integer(max_fabric_transfers, "max_fabric_transfers", 0)
        if not hosts:
            raise ValueError(
                "a fabric transfer bound requires an explicit host partition"
            )
    if hosts:
        if len(hosts) < 2:
            raise ValueError("hosted fused reduction requires at least two hosts")
        _partition(topology, hosts)
    return tuple(sorted(hosts, key=lambda host: host.members))


def _host_masks(hosts):
    return tuple(sum(1 << rank for rank in host.members) for host in hosts)


def _whole_host_sum(origins, masks):
    return all((origins & host) in (0, host) for host in masks)


def _shape(topology, request):
    if not isinstance(topology, Topology) or not isinstance(request, Request):
        raise TypeError("fused reduction requires a Topology and a built-in request")
    if request.collective not in _SUMS:
        raise ValueError("fused reduction supports allreduce and reduce-scatter")
    return request.input_count(topology.ranks, 0)


def _output_lanes(request, ranks):
    if request.collective is Collective.ALLREDUCE:
        return (range(request.chunks),) * ranks
    return tuple(
        range(rank * request.chunks, (rank + 1) * request.chunks)
        for rank in range(ranks)
    )


def _wire_buckets(operations):
    rounds = {}
    for operation in operations:
        rounds.setdefault(operation.wire_round, []).append(operation)
    if rounds and max(rounds) + 1 != len(rounds):
        raise ValueError("fused wire rounds must be consecutive from zero in each step")
    return tuple(rounds[index] for index in range(len(rounds)))


def _trace_stats(trace, work):
    topology = trace.topology
    ranks, lanes = topology.ranks, _shape(topology, trace.request)
    work.charge(
        ranks * lanes
        + len(topology.links)
        + sum(len(group.links) for group in topology.capacity_groups)
    )
    groups = topology.groups_by_link()
    host_masks = _host_masks(trace.hosts)
    rank_hosts = {
        rank: mask
        for host, mask in zip(trace.hosts, host_masks, strict=True)
        for rank in host.members
    }
    capacities = {(edge.source, edge.target): edge.capacity for edge in topology.links}
    current = [[Slot(rank, lane) for lane in range(lanes)] for rank in range(ranks)]
    masks = [[1 << rank] * lanes for rank in range(ranks)]
    known = {slot for row in current for slot in row}
    full = (1 << ranks) - 1
    peak = transfers = wire_rounds = fabric = 0
    group_peaks = {group.name: 0 for group in topology.capacity_groups}
    for step, operations in enumerate(trace.steps):
        work.charge(1 + len(operations))
        wire_rounds += len(_wire_buckets(operations))
        link_uses, group_uses, pending = Counter(), Counter(), {}
        for op in operations:
            source, target = op.source.rank, op.target.rank
            lane = op.lane
            edge = source, target
            if edge not in capacities or lane >= lanes:
                raise ValueError(
                    f"fused step {step} uses an unavailable directed link or lane"
                )
            combines = isinstance(op, ReceiveReduce)
            if op.source != current[source][lane] or (
                combines and op.accumulator != current[target][lane]
            ):
                raise ValueError(
                    f"fused step {step} must read the current step-start accumulators"
                )
            if op.target in known or (target, lane) in pending:
                raise ValueError(
                    f"fused step {step} requires one fresh write per receiving lane"
                )
            incoming, local = masks[source][lane], masks[target][lane]
            if combines:
                if incoming & local:
                    raise ValueError(f"fused step {step} would add a contributor twice")
            elif incoming != full or local == full:
                raise ValueError(
                    f"fused step {step} must copy a complete result to an incomplete receiver"
                )
            origins = incoming | local
            if host_masks:
                work.charge(len(host_masks))
                home = rank_hosts[target]
                if rank_hosts[source] != home:
                    if not _whole_host_sum(incoming, host_masks):
                        raise ValueError(
                            f"fused step {step} transports an incomplete host sum across the fabric"
                        )
                    fabric += 1
                if (
                    combines
                    and origins & ~home
                    and not (
                        _whole_host_sum(incoming, host_masks)
                        and _whole_host_sum(local, host_masks)
                    )
                ):
                    raise ValueError(f"fused step {step} combines incomplete host sums")
            pending[target, lane] = (op.target, origins)
            known.add(op.target)
            resource = op.wire_round, edge
            link_uses[resource] += 1
            if link_uses[resource] > capacities[edge]:
                raise ValueError(
                    f"fused step {step} wire round {op.wire_round} exceeds directed link capacity for {edge}"
                )
            work.charge(len(groups[edge]))
            for group in groups[edge]:
                resource = op.wire_round, group.name
                group_uses[resource] += 1
                if group_uses[resource] > group.capacity:
                    raise ValueError(
                        f"fused step {step} wire round {op.wire_round} exceeds capacity group {group.name!r}"
                    )
        for (rank, lane), (slot, origins) in pending.items():
            current[rank][lane], masks[rank][lane] = slot, origins
        transfers += len(operations)
        peak = max(peak, max(link_uses.values(), default=0))
        for (_, name), load in group_uses.items():
            group_peaks[name] = max(group_peaks[name], load)
    if trace.max_fabric_transfers is not None and fabric > trace.max_fabric_transfers:
        raise ValueError("fused trace exceeds its fabric transfer bound")
    for rank, row in enumerate(_output_lanes(trace.request, ranks)):
        for offset, lane in enumerate(row):
            if (
                trace.outputs[rank][offset] != current[rank][lane].index
                or masks[rank][lane] != full
            ):
                raise ValueError(
                    f"rank {rank} fused output {offset} has incorrect collective provenance"
                )
    return FusedReductionStats(
        ranks,
        len(trace.steps),
        transfers,
        peak,
        tuple(group_peaks.items()),
        wire_rounds,
        fabric if trace.hosts else None,
    )


def validate_fused_reduction(
    trace: FusedReductionTrace, *, max_work_items: int = DEFAULT_FUSED_WORK_ITEMS
) -> FusedReductionStats:
    """Replay the step-start snapshots and verify every directed load and origin."""
    try:
        return _trace_stats(trace, _Work(max_work_items))
    except _WorkLimit as error:
        raise ValueError("fused trace verification exceeds its work budget") from error


def expand_fused_reduction(
    trace: FusedReductionTrace, *, max_work_items: int = DEFAULT_FUSED_WORK_ITEMS
) -> Plan:
    """Produce a portable Plan with receives and their local reductions in order."""
    validate_fused_reduction(trace, max_work_items=max_work_items)
    ranks = trace.topology.ranks
    lanes = _shape(trace.topology, trace.request)
    next_slot = [lanes] * ranks
    for step in trace.steps:
        for op in step:
            rank = op.target.rank
            next_slot[rank] = max(next_slot[rank], op.target.index + 1)
    rounds = []
    for step in trace.steps:
        sums = []
        for bucket in _wire_buckets(step):
            sends = []
            for op in bucket:
                if isinstance(op, ReceiveCopy):
                    sends.append(Transfer(op.source, op.target))
                    continue
                rank = op.target.rank
                temporary = Slot(rank, next_slot[rank])
                next_slot[rank] += 1
                sends.append(Transfer(op.source, temporary))
                sums.append(Reduce((op.accumulator, temporary), op.target))
            rounds.append(sends)
        if sums:
            rounds.append(sums)
    plan = Plan(trace.topology, trace.request, rounds, trace.outputs)
    validate(plan)
    return plan


def fused_reduction_document(trace: FusedReductionTrace) -> dict:
    def instruction(op):
        result = {"lane": op.lane, "source": _slot_document(op.source)}
        if isinstance(op, ReceiveReduce):
            result["accumulator"] = _slot_document(op.accumulator)
        else:
            result["kind"] = "copy"
        result["target"] = _slot_document(op.target)
        if op.wire_round:
            result["wire_round"] = op.wire_round
        return result

    document = {
        "format": FUSED_REDUCTION_FORMAT,
        "topology": topology_document(trace.topology),
        "request": _request_document(trace.request),
        "steps": [[instruction(op) for op in step] for step in trace.steps],
        "outputs": [list(row) for row in trace.outputs],
    }
    if trace.hosts:
        document["hierarchy"] = {
            "format": HIERARCHY_FORMAT,
            "groups": [
                {"leader": host.leader, "members": list(host.members)}
                for host in trace.hosts
            ],
        }
    if trace.max_fabric_transfers is not None:
        document["max_fabric_transfers"] = trace.max_fabric_transfers
    return document


def read_fused_reduction(
    document, *, max_work_items: int = DEFAULT_FUSED_WORK_ITEMS
) -> FusedReductionTrace:
    def instruction(value):
        if isinstance(value, dict) and value.get("kind") == "copy":
            fields = _record(
                value,
                "receive-copy operation",
                ("kind", "lane", "source", "target"),
                ("wire_round",),
            )
            return ReceiveCopy(
                fields["lane"],
                _read_slot(fields["source"]),
                _read_slot(fields["target"]),
                fields.get("wire_round", 0),
            )
        fields = _record(
            value,
            "receive-reduce operation",
            ("lane", "source", "accumulator", "target"),
            ("wire_round",),
        )
        return ReceiveReduce(
            fields["lane"],
            *(_read_slot(fields[name]) for name in ("source", "accumulator", "target")),
            wire_round=fields.get("wire_round", 0),
        )

    fields = _record(
        document,
        "fused reduction",
        ("format", "topology", "request", "steps", "outputs"),
        ("hierarchy", "max_fabric_transfers"),
    )
    if fields["format"] != FUSED_REDUCTION_FORMAT:
        raise ValueError(f"expected fused reduction format {FUSED_REDUCTION_FORMAT}")
    request = _read_request(fields["request"])
    if isinstance(request, Request):
        trace = FusedReductionTrace(
            read_topology(fields["topology"]),
            request,
            tuple(
                tuple(map(instruction, _array(step, "fused step")))
                for step in _array(fields["steps"], "fused steps")
            ),
            tuple(
                tuple(_array(row, "fused rank outputs"))
                for row in _array(fields["outputs"], "fused outputs")
            ),
            read_hierarchy(fields["hierarchy"]) if "hierarchy" in fields else (),
            fields.get("max_fabric_transfers"),
        )
        validate_fused_reduction(trace, max_work_items=max_work_items)
        return trace
    raise ValueError("fused reduction requires a built-in request")
