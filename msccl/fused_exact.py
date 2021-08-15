# Licensed under the MIT License.

"""Bounded minimum-step search for receive-and-reduce collectives."""

from . import exact
from .bounds import _distances, _Work, _WorkLimit
from .fused_reduction import (
    DEFAULT_FUSED_WORK_ITEMS,
    FusedReductionTrace,
    ReceiveReduce,
    _output_lanes,
    _shape,
    validate_fused_reduction,
)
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
    def __init__(self, topology, request, lanes, deadline):
        try:
            import z3
        except ImportError as error:
            raise ValueError(
                "exact fused planning requires z3-solver; install msccl-planner[exact]"
            ) from error

        self.z3 = z3
        self.context = z3.Context()
        self.solver = z3.Solver(ctx=self.context)
        self.solver.set(random_seed=0, threads=1)
        self.deadline = deadline
        self.topology = topology
        self.request = request
        self.lanes = lanes
        ranks = topology.ranks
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
        for edge, flags in zip(links, moves, strict=True):
            self._limit(flags, edge.capacity)
        for capacity, edges in self.groups:
            self._limit(tuple(flag for edge in edges for flag in moves[edge]), capacity)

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
                    self.solver.add(z3.Implies(move, (local & source) == self.empty))
                    updated = updated | z3.If(move, source, self.empty)
                result = z3.BitVec(
                    f"origins_{step + 1}_{rank}_{lane}", ranks, ctx=self.context
                )
                self.solver.add(result == updated)
                row.append(result)
            after.append(tuple(row))
        self.moves.append(moves)
        self.masks.append(tuple(after))

    def witness(self, steps):
        while len(self.moves) < steps:
            self._append_step()
        conditions = tuple(
            self.masks[steps][rank][lane] == self.full
            for rank, row in enumerate(self.output_lanes)
            for lane in row
        )
        self.solver.set(timeout=exact._budget_ms(self.deadline))
        status = self.solver.check(*conditions)
        if status == self.z3.sat:
            return self.solver.model()
        if status == self.z3.unsat:
            return None
        reason = self.solver.reason_unknown()
        raise FusedReductionError(
            "timeout" if reason in ("timeout", "canceled") else "solver-unknown",
            f"fused planning stopped at {steps} steps ({reason}); minimum remains unproved",
        )

    def materialize(self, model, horizon):
        ranks = self.topology.ranks
        current = [
            [Slot(rank, lane) for lane in range(self.lanes)] for rank in range(ranks)
        ]
        fresh = [self.lanes] * ranks
        steps = []
        for flags in self.moves[:horizon]:
            operations = []
            for edge, active in zip(self.topology.links, flags, strict=True):
                for lane, condition in enumerate(active):
                    if self.z3.is_true(model.eval(condition, model_completion=True)):
                        version = Slot(edge.target, fresh[edge.target])
                        operations.append(
                            ReceiveReduce(
                                lane,
                                current[edge.source][lane],
                                current[edge.target][lane],
                                version,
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
                needed.update((operation.source, operation.accumulator))
            required.append(used)
        return FusedReductionTrace(
            self.topology, self.request, tuple(reversed(required)), outputs
        )


def _solve(topology, request, lanes, maximum, deadline, work):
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
    requested = min(maximum, ranks * lanes * (ranks - 1))
    terms_per_step = (
        ranks
        * lanes
        * (
            ranks
            + 3 * len(topology.links)
            + sum(len(group.links) for group in topology.capacity_groups)
        )
    )
    available = min(work.remaining, exact._MAX_MODEL_TERMS) // terms_per_step
    limit = min(requested, available)
    result = None
    if lower <= limit:
        encoding = _FusedEncoding(topology, request, lanes, deadline)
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
        raise FusedReductionError(
            "infeasible", f"no fused reduction satisfies the model within {limit} steps"
        )
    steps, model = result
    return encoding.materialize(model, steps)


def compile_fused_reduction(
    topology: Topology,
    request: Request,
    *,
    max_steps: int,
    timeout_ms: int = exact.DEFAULT_EXACT_TIMEOUT_MS,
    max_work_items: int = DEFAULT_FUSED_WORK_ITEMS,
) -> FusedReductionTrace:
    """Prove a minimum-step trace with one incoming accumulator per lane per step."""
    lanes = _shape(topology, request)
    _integer(max_steps, "max_steps", 0)
    deadline = exact._exact_deadline(timeout_ms)
    try:
        trace = _solve(
            topology, request, lanes, max_steps, deadline, _Work(max_work_items)
        )
    except _WorkLimit as error:
        raise FusedReductionError(
            "work-limit", "fused planning exceeds its work budget"
        ) from error
    except exact._ExactUnproved as error:
        raise FusedReductionError(error.reason, str(error)) from error
    validate_fused_reduction(trace, max_work_items=max_work_items)
    return trace
