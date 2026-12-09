# Licensed under the MIT License.

"""Bounded minimum-step search for receive-and-reduce collectives."""

from collections.abc import Iterable
from dataclasses import replace

from . import exact
from .bounds import _distances, _Work, _WorkLimit
from .fused_reduction import (
    DEFAULT_FUSED_WORK_ITEMS,
    FusedReductionTrace,
    ReceiveCopy,
    ReceiveReduce,
    _host_layout,
    _host_masks,
    _output_lanes,
    _shape,
    validate_fused_reduction,
)
from .hierarchy import RankGroup
from .model import Request, Slot, Topology, _integer


class FusedReductionError(ValueError):
    """A bounded search ended without proving a minimum-step fused trace."""

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


def _step_floor(topology, deadline, work):
    ranks = topology.ranks
    work.charge(ranks * (ranks + len(topology.links)))
    neighbors = [[] for _ in range(ranks)]
    for edge in topology.links:
        neighbors[edge.source].append(edge.target)
    # One update joins at most two older accumulators.
    lower = (ranks - 1).bit_length()
    for rank in range(ranks):
        exact._budget_ms(deadline)
        distance = _distances(rank, neighbors)
        if len(distance) < ranks:
            raise FusedReductionError(
                "unreachable",
                f"rank {rank} cannot reach every fused reduction destination",
            )
        lower = max(lower, max(distance.values()))
    return lower


class _FusedEncoding:
    def __init__(
        self, topology, request, lanes, deadline, *, hosts=(), fabric_budget=None
    ):
        try:
            import z3
        except ImportError as error:
            raise ValueError(
                "exact fused planning requires z3-solver; install commscheduler-planner[exact]"
            ) from error

        self.z3 = z3
        self.context = z3.Context()
        self.solver = z3.Solver(ctx=self.context)
        self.solver.set(random_seed=0, threads=1)
        self.deadline = deadline
        self.topology = topology
        self.request = request
        self.lanes = lanes
        self.hosts = hosts
        self.fabric_budget = fabric_budget
        ranks = topology.ranks
        host_masks = _host_masks(hosts)
        self.host_masks = tuple(
            z3.BitVecVal(mask, ranks, ctx=self.context) for mask in host_masks
        )
        self.rank_hosts = {
            rank: mask
            for group, mask in zip(hosts, host_masks, strict=True)
            for rank in group.members
        }
        self.outside_host = {
            rank: z3.BitVecVal(((1 << ranks) - 1) ^ mask, ranks, ctx=self.context)
            for rank, mask in self.rank_hosts.items()
        }
        self.fabric_edges = tuple(
            index
            for index, edge in enumerate(topology.links)
            if hosts and self.rank_hosts[edge.source] != self.rank_hosts[edge.target]
        )
        self.fabric_edge_set = frozenset(self.fabric_edges)
        self.output_lanes = _output_lanes(request, ranks)
        self.full = z3.BitVecVal((1 << ranks) - 1, ranks, ctx=self.context)
        self.empty = z3.BitVecVal(0, ranks, ctx=self.context)
        self.masks = [
            tuple(
                (z3.BitVecVal(1 << rank, ranks, ctx=self.context),) * lanes
                for rank in range(ranks)
            )
        ]
        self.incoming = [[] for _ in range(ranks)]
        link_ids = {}
        for index, edge in enumerate(topology.links):
            self.incoming[edge.target].append(index)
            link_ids[edge.source, edge.target] = index
        self.groups = tuple(
            (group.capacity, tuple(link_ids[link] for link in group.links))
            for group in topology.capacity_groups
        )
        self.moves = []

    def _limit(self, flags, capacity):
        if len(flags) > capacity:
            self.solver.add(self.z3.AtMost(*flags, capacity))

    def _constrain_capacity(self, moves):
        for edge, flags in zip(self.topology.links, moves, strict=True):
            self._limit(flags, edge.capacity)
        for capacity, edges in self.groups:
            self._limit(tuple(flag for edge in edges for flag in moves[edge]), capacity)

    def _place_transfers(self, moves):
        self._constrain_capacity(moves)

    def _wire_round(self, model, step, edge, lane):
        return 0

    def _whole_host_sum(self, origins):
        return self.z3.And(
            *(
                self.z3.Or((origins & host) == self.empty, (origins & host) == host)
                for host in self.host_masks
            )
        )

    def _can_receive(self, local, source, edge):
        separate = (local & source) == self.empty
        if not self.hosts:
            return separate
        z3 = self.z3
        rank = self.topology.links[edge].target
        local_result = ((local | source) & self.outside_host[rank]) == self.empty
        whole_source = self._whole_host_sum(source)
        combine = z3.And(
            separate,
            z3.Or(local_result, z3.And(whole_source, self._whole_host_sum(local))),
        )
        copy = z3.And(source == self.full, local != self.full)
        allowed = z3.Or(combine, copy)
        return (
            z3.And(allowed, whole_source) if edge in self.fabric_edge_set else allowed
        )

    def _append_step(self):
        z3 = self.z3
        step = len(self.moves)
        ranks = self.topology.ranks
        links = self.topology.links
        moves = tuple(
            tuple(
                z3.Bool(f"send_{step}_{index}_{lane}", ctx=self.context)
                for lane in range(self.lanes)
            )
            for index in range(len(links))
        )
        self._place_transfers(moves)

        before, after = self.masks[-1], []
        for rank, edges in enumerate(self.incoming):
            exact._budget_ms(self.deadline)
            row = []
            for lane in range(self.lanes):
                local = before[rank][lane]
                updated = local
                arrivals = tuple(moves[edge][lane] for edge in edges)
                self._limit(arrivals, 1)
                for edge, move in zip(edges, arrivals, strict=True):
                    source = before[links[edge].source][lane]
                    self.solver.add(
                        z3.Implies(move, self._can_receive(local, source, edge))
                    )
                    updated = updated | z3.If(move, source, self.empty)
                result = z3.BitVec(
                    f"origins_{step + 1}_{rank}_{lane}", ranks, ctx=self.context
                )
                self.solver.add(result == updated)
                row.append(result)
            after.append(tuple(row))
        self.moves.append(moves)
        self.masks.append(tuple(after))

    def _goals_at(self, steps):
        while len(self.moves) < steps:
            self._append_step()
        goals = tuple(
            self.masks[steps][rank][lane] == self.full
            for rank, row in enumerate(self.output_lanes)
            for lane in row
        )
        if self.fabric_budget is not None:
            flags = tuple(
                move
                for step in self.moves[:steps]
                for edge in self.fabric_edges
                for move in step[edge]
            )
            if len(flags) > self.fabric_budget:
                return (*goals, self.z3.AtMost(*flags, self.fabric_budget))
        return goals

    def _query(self, conditions, description):
        self.solver.set(timeout=exact._budget_ms(self.deadline))
        status = self.solver.check(*conditions)
        if status == self.z3.sat:
            return self.solver.model()
        if status == self.z3.unsat:
            return None
        reason = self.solver.reason_unknown()
        raise FusedReductionError(
            "timeout" if reason in ("timeout", "canceled") else "solver-unknown",
            f"fused planning stopped at {description} ({reason}); minimum remains unproved",
        )

    def witness(self, steps):
        return self._query(self._goals_at(steps), f"{steps} steps")

    def materialize(self, model, horizon):
        ranks = self.topology.ranks
        current = [
            [Slot(rank, lane) for lane in range(self.lanes)] for rank in range(ranks)
        ]
        fresh = [self.lanes] * ranks
        steps = []
        for step_index, flags in enumerate(self.moves[:horizon]):
            operations = []
            for edge_index, (edge, active) in enumerate(
                zip(self.topology.links, flags, strict=True)
            ):
                for lane, condition in enumerate(active):
                    if self.z3.is_true(model.eval(condition, model_completion=True)):
                        version = Slot(edge.target, fresh[edge.target])
                        wire_round = self._wire_round(
                            model, step_index, edge_index, lane
                        )
                        source = current[edge.source][lane]
                        copy = self.hosts and self.z3.is_true(
                            model.eval(
                                self.masks[step_index][edge.source][lane] == self.full
                            )
                        )
                        if copy:
                            operations.append(
                                ReceiveCopy(lane, source, version, wire_round)
                            )
                        else:
                            operations.append(
                                ReceiveReduce(
                                    lane,
                                    source,
                                    current[edge.target][lane],
                                    version,
                                    wire_round,
                                )
                            )
                        fresh[edge.target] += 1
            for operation in operations:
                current[operation.target.rank][operation.lane] = operation.target
            steps.append(tuple(operations))
        outputs = tuple(
            tuple(current[rank][lane].index for lane in row)
            for rank, row in enumerate(self.output_lanes)
        )
        # Keep the producers of requested outputs and the snapshots they read.
        needed = {
            Slot(rank, index) for rank, row in enumerate(outputs) for index in row
        }
        required = []
        for step in reversed(steps):
            used = tuple(operation for operation in step if operation.target in needed)
            for operation in used:
                needed.add(operation.source)
                if isinstance(operation, ReceiveReduce):
                    needed.add(operation.accumulator)
            # Removing an unused accumulator can leave a gap in its step's
            # transfer order. Compact round numbers without changing occupancy.
            rounds = {
                old: new
                for new, old in enumerate(sorted({op.wire_round for op in used}))
            }
            required.append(
                tuple(
                    op
                    if op.wire_round == rounds[op.wire_round]
                    else replace(op, wire_round=rounds[op.wire_round])
                    for op in used
                )
            )
        return FusedReductionTrace(
            self.topology,
            self.request,
            tuple(reversed(required)),
            outputs,
            self.hosts,
            self.fabric_budget,
        )


class _PackedEncoding(_FusedEncoding):
    def __init__(
        self,
        topology,
        request,
        lanes,
        deadline,
        wire_budget,
        per_step,
        *,
        hosts=(),
        fabric_budget=None,
    ):
        super().__init__(
            topology, request, lanes, deadline, hosts=hosts, fabric_budget=fabric_budget
        )
        self.wire_budget = wire_budget
        self.per_step = per_step
        self.spans = []
        self.positions = []

    def _place_transfers(self, moves):
        z3 = self.z3
        step = len(self.spans)
        span = z3.Int(f"wire_span_{step}", ctx=self.context)
        self.solver.add(span >= 0, span <= self.per_step)
        positions = tuple(
            tuple(
                z3.Int(f"wire_round_{step}_{edge}_{lane}", ctx=self.context)
                for lane in range(self.lanes)
            )
            for edge in range(len(moves))
        )
        parameters = tuple(
            tuple(zip(flags, order, strict=True))
            for flags, order in zip(moves, positions, strict=True)
        )
        for row in parameters:
            exact._budget_ms(self.deadline)
            for move, position in row:
                self.solver.add(
                    z3.Implies(move, z3.And(position >= 0, position < span))
                )
        for wire_round in range(self.per_step):
            exact._budget_ms(self.deadline)
            self._constrain_capacity(
                tuple(
                    tuple(
                        z3.And(move, position == wire_round) for move, position in row
                    )
                    for row in parameters
                )
            )
        self.spans.append(span)
        self.positions.append(positions)

    def _wire_round(self, model, step, edge, lane):
        return model.eval(
            self.positions[step][edge][lane], model_completion=True
        ).as_long()

    def witness(self, steps, *, max_wire_rounds=None):
        goals = self._goals_at(steps)
        budget = self.wire_budget if max_wire_rounds is None else max_wire_rounds
        fits = self.z3.Sum(self.spans[:steps]) <= budget
        return self._query((*goals, fits), f"{steps} steps and {budget} wire rounds")

    def minimize_wire_rounds(self, steps, model):
        def witness_rounds(trace):
            return sum(
                len({op.wire_round for op in operations}) for operations in trace.steps
            )

        trace = self.materialize(model, steps)
        lower, upper = steps, witness_rounds(trace)
        while lower < upper:
            probe = (lower + upper) // 2
            witness = self.witness(steps, max_wire_rounds=probe)
            if witness is None:
                lower = probe + 1
            else:
                trace = self.materialize(witness, steps)
                upper = witness_rounds(trace)
                if not lower <= upper <= probe:
                    raise RuntimeError(
                        "fused wire round witness contradicts a proven bound"
                    )
        if lower != upper:
            raise RuntimeError("fused wire round witness has fewer rounds than steps")
        return trace


def _solve(
    topology,
    request,
    lanes,
    maximum,
    deadline,
    work,
    *,
    wire_budget,
    hosts,
    fabric_budget,
):
    ranks = topology.ranks
    work.charge(ranks * lanes)
    if ranks == 1:
        return FusedReductionTrace(topology, request, (), (tuple(range(lanes)),))
    lower = _step_floor(topology, deadline, work)
    if lower > maximum:
        raise FusedReductionError(
            "infeasible", f"fused provenance requires at least {lower} steps"
        )

    # Every nonempty step adds a contributor to some rank and lane, so idle
    # steps can be removed before reaching this publication bound.
    publications = ranks * lanes * (ranks - 1)
    requested = min(maximum, publications)
    groups = sum(len(group.links) for group in topology.capacity_groups)
    links = len(topology.links)
    terms_per_step = ranks * lanes * (ranks + 3 * links + groups)
    if hosts:
        terms_per_step += ranks * lanes * links * (4 + 3 * len(hosts))
    if wire_budget is not None:
        # A nonempty step uses a wire round. Packing one publication in each
        # round is a finite upper bound, even when capacities are shared.
        wire_budget = min(wire_budget, publications)
        if wire_budget < lower:
            raise FusedReductionError(
                "infeasible", f"fused provenance requires at least {lower} wire rounds"
            )
        requested = min(requested, wire_budget)
        per_step = min(wire_budget, ranks * lanes)
        terms_per_step += lanes * (3 * links + per_step * (links + groups))
    available = min(work.remaining, exact._MAX_MODEL_TERMS) // terms_per_step
    limit = min(requested, available)
    result = None
    if lower <= limit:
        encoding = (
            _FusedEncoding(
                topology,
                request,
                lanes,
                deadline,
                hosts=hosts,
                fabric_budget=fabric_budget,
            )
            if wire_budget is None
            else _PackedEncoding(
                topology,
                request,
                lanes,
                deadline,
                wire_budget,
                per_step,
                hosts=hosts,
                fabric_budget=fabric_budget,
            )
        )
        result = exact._search(encoding, lower, limit)
    if result is None:
        if limit < requested:
            reason = (
                "work-limit"
                if work.remaining < exact._MAX_MODEL_TERMS
                else "model-limit"
            )
            raise FusedReductionError(
                reason, f"fused model budget prevents searching past {limit} steps"
            )
        bandwidth = "" if wire_budget is None else f" and {wire_budget} wire rounds"
        fabric = (
            "" if fabric_budget is None else f" and {fabric_budget} fabric transfers"
        )
        raise FusedReductionError(
            "infeasible",
            f"no fused reduction satisfies the model within {limit} steps{bandwidth}{fabric}",
        )
    steps, model = result
    if isinstance(encoding, _PackedEncoding):
        return encoding.minimize_wire_rounds(steps, model)
    return encoding.materialize(model, steps)


def compile_fused_reduction(
    topology: Topology,
    request: Request,
    *,
    max_steps: int,
    max_wire_rounds: int | None = None,
    hosts: Iterable[RankGroup] = (),
    max_fabric_transfers: int | None = None,
    timeout_ms: int = exact.DEFAULT_EXACT_TIMEOUT_MS,
    max_work_items: int = DEFAULT_FUSED_WORK_ITEMS,
) -> FusedReductionTrace:
    """Prove a minimum-step trace, then a minimum wire-round count if bounded.

    With no wire-round bound each step uses one round. Passing a bound allows
    several capacity-limited transfer rounds inside a step. All operands still
    come from the beginning of that step.

    A host partition permits forwarding a complete result by copy. Fabric
    transfers carry unions of whole host sums and honor the optional quota.
    """
    lanes = _shape(topology, request)
    _integer(max_steps, "max_steps", 0)
    if max_wire_rounds is not None:
        _integer(max_wire_rounds, "max_wire_rounds", 0)
    hosts = _host_layout(topology, hosts, max_fabric_transfers)
    deadline = exact._exact_deadline(timeout_ms)
    try:
        trace = _solve(
            topology,
            request,
            lanes,
            max_steps,
            deadline,
            _Work(max_work_items),
            wire_budget=max_wire_rounds,
            hosts=hosts,
            fabric_budget=max_fabric_transfers,
        )
    except _WorkLimit as error:
        raise FusedReductionError(
            "work-limit", "fused planning exceeds its work budget"
        ) from error
    except exact._ExactUnproved as error:
        raise FusedReductionError(error.reason, str(error)) from error
    validate_fused_reduction(trace, max_work_items=max_work_items)
    return trace
