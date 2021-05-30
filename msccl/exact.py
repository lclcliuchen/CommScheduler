# Licensed under the MIT License.

"""Minimum-round scheduling for copy collectives using a bounded Boolean model."""

from collections import defaultdict, deque
from time import monotonic_ns

from .check import validate
from .model import Collective, CustomRequest, Plan, Slot, Transfer

DEFAULT_EXACT_TIMEOUT_MS = 10_000
_MAX_TIMEOUT_MS = (1 << 31) - 1
_MAX_LAYOUT_SLOTS = 100_000
_MAX_MODEL_TERMS = 100_000


def _copy_layout(topology, request):
    ranks = topology.ranks
    if ranks > _MAX_LAYOUT_SLOTS:
        raise ValueError(f"exact planning layout exceeds {_MAX_LAYOUT_SLOTS} rank and slot entries")
    input_counts = tuple(request.input_count(ranks, rank) for rank in range(ranks))
    output_count = (
        sum(map(len, request.output_sources))
        if isinstance(request, CustomRequest)
        else ranks * request.output_count(ranks)
    )
    if ranks + sum(input_counts) + output_count > _MAX_LAYOUT_SLOTS:
        raise ValueError(f"exact planning layout exceeds {_MAX_LAYOUT_SLOTS} rank and slot entries")

    if isinstance(request, CustomRequest):
        if any(len(sources) != 1 for row in request.output_sources for sources in row):
            raise ValueError("exact routing supports copy-only custom collectives")
        return tuple(tuple(origin for (origin,) in row) for row in request.output_sources)
    if request.collective is Collective.BROADCAST:
        origins = tuple(Slot(request.root, chunk) for chunk in range(request.chunks))
        return (origins,) * ranks
    if request.collective is Collective.ALLGATHER:
        origins = tuple(Slot(rank, chunk) for rank in range(ranks) for chunk in range(request.chunks))
        return (origins,) * ranks
    if request.collective is Collective.ALLTOALL:
        return tuple(
            tuple(Slot(source, rank * request.chunks + chunk)
                  for source in range(ranks) for chunk in range(request.chunks))
            for rank in range(ranks)
        )
    raise ValueError(f"exact routing does not support reduction collective {request.collective.value!r}")


def _distances(root, outgoing):
    distances = {root: 0}
    queue = deque((root,))
    while queue:
        rank = queue.popleft()
        for peer in outgoing[rank]:
            if peer not in distances:
                distances[peer] = distances[rank] + 1
                queue.append(peer)
    return distances


def _round_bounds(topology, deliveries):
    outgoing = [[] for _ in range(topology.ranks)]
    for link in topology.links:
        outgoing[link.source].append(link.target)
    distances = {rank: _distances(rank, outgoing) for rank in sorted({slot.rank for slot in deliveries})}
    lower = upper = 0
    for origin, targets in deliveries.items():
        reachable = distances[origin.rank]
        missing = sorted(targets - reachable.keys())
        if missing:
            raise ValueError(f"rank {origin.rank} cannot reach requested output ranks {missing}")
        lower = max(lower, *(reachable[rank] for rank in targets))
        # A source can send each chunk along one shortest-path tree. One transfer
        # per round supplies a feasible upper bound under all capacity groups.
        upper += len(reachable) - 1
    return lower, upper


class _CopyEncoding:
    def __init__(self, topology, deliveries, deadline):
        try:
            import z3
        except ImportError as error:
            raise ValueError("exact routing requires z3-solver; install msccl-planner[exact]") from error

        self.z3 = z3
        self.context = z3.Context()
        self.solver = z3.Solver(ctx=self.context)
        self.solver.set(random_seed=0, threads=1)
        self.deadline = deadline
        self.links = topology.links
        self.origins = tuple(sorted(deliveries))
        self.goals = tuple((index, rank) for index, origin in enumerate(self.origins)
                           for rank in sorted(deliveries[origin]))
        self.incoming = [[] for _ in range(topology.ranks)]
        edge_index = {}
        for index, link in enumerate(self.links):
            self.incoming[link.target].append(index)
            edge_index[(link.source, link.target)] = index
        self.groups = tuple(
            (group.capacity, tuple(edge_index[link] for link in group.links))
            for group in topology.capacity_groups
        )
        self.sends = []
        self.available = [tuple(
            tuple(z3.BoolVal(rank == origin.rank, ctx=self.context) for rank in range(topology.ranks))
            for origin in self.origins
        )]

    def _remaining_ms(self):
        remaining = self.deadline - monotonic_ns()
        if remaining <= 0:
            raise ValueError("exact planning timed out before establishing a minimum")
        return min(_MAX_TIMEOUT_MS, (remaining + 999_999) // 1_000_000)

    def _limit(self, terms, capacity):
        if len(terms) > capacity:
            self.solver.add(self.z3.AtMost(*terms, capacity))

    def _append_round(self):
        z3 = self.z3
        step = len(self.sends)
        before = self.available[-1]
        sends = []
        for edge, link in enumerate(self.links):
            self._remaining_ms()
            moves = tuple(z3.Bool(f"send_{step}_{edge}_{i}", ctx=self.context)
                          for i in range(len(self.origins)))
            sends.append(moves)
            self._limit(moves, link.capacity)
            for i, move in enumerate(moves):
                self.solver.add(z3.Implies(move, z3.And(before[i][link.source], z3.Not(before[i][link.target]))))
        for capacity, edges in self.groups:
            self._remaining_ms()
            self._limit(tuple(move for edge in edges for move in sends[edge]), capacity)

        after = []
        for origin, earlier in enumerate(before):
            self._remaining_ms()
            row = []
            for rank, incoming in enumerate(self.incoming):
                arrivals = tuple(sends[edge][origin] for edge in incoming)
                # Multiple arrivals of the same original chunk are redundant. Keep
                # one storage slot for a rank's first copy and reuse it thereafter.
                self._limit(arrivals, 1)
                present = z3.Bool(f"have_{step + 1}_{origin}_{rank}", ctx=self.context)
                self.solver.add(present == z3.Or(earlier[rank], *arrivals))
                row.append(present)
            after.append(tuple(row))
        self.sends.append(tuple(sends))
        self.available.append(tuple(after))

    def witness(self, rounds):
        while len(self.sends) < rounds:
            self._append_round()
        goals = [self.available[rounds][origin][rank] for origin, rank in self.goals]
        self.solver.set(timeout=self._remaining_ms())
        status = self.solver.check(*goals)
        if status == self.z3.sat:
            return self.solver.model()
        if status == self.z3.unsat:
            return None
        reason = self.solver.reason_unknown()
        raise ValueError(f"exact planning stopped at {rounds} rounds ({reason}); minimum remains unproved")

    def materialize(self, topology, request, layout, model, rounds):
        next_slots = [request.input_count(topology.ranks, rank) for rank in range(topology.ranks)]
        stored = {(origin, origin.rank): origin for origin in self.origins}
        schedule = []
        for sends in self.sends[:rounds]:
            operations = []
            incoming = {}
            for link, moves in zip(self.links, sends, strict=True):
                for origin, move in zip(self.origins, moves, strict=True):
                    if self.z3.is_true(model.eval(move, model_completion=True)):
                        slot = Slot(link.target, next_slots[link.target])
                        next_slots[link.target] += 1
                        operations.append(Transfer(stored[(origin, link.source)], slot))
                        incoming[(origin, link.target)] = slot
            stored.update(incoming)
            schedule.append(tuple(operations))
        outputs = tuple(
            tuple(origin.index if origin.rank == rank else stored[(origin, rank)].index for origin in row)
            for rank, row in enumerate(layout)
        )
        return Plan(topology, request, tuple(schedule), outputs)


def _search(encoding, lower, limit):
    rounds, unsat = lower, lower - 1
    while True:
        model = encoding.witness(rounds)
        if model is not None:
            break
        if rounds == limit:
            return None
        unsat = rounds
        rounds = min(limit, lower + 2 * (rounds - lower) + 1)

    # Reusing later constraints is sound: a shorter witness extends by idling.
    while unsat + 1 < rounds:
        candidate = (unsat + rounds) // 2
        witness = encoding.witness(candidate)
        if witness is None:
            unsat = candidate
        else:
            rounds, model = candidate, witness
    return rounds, model


def _compile_exact_plan(topology, request, *, max_rounds, timeout_ms):
    if max_rounds is not None and (type(max_rounds) is not int or max_rounds < 0):
        raise ValueError("max_rounds must be a nonnegative integer")
    if type(timeout_ms) is not int or not 1 <= timeout_ms <= _MAX_TIMEOUT_MS:
        raise ValueError(f"timeout_ms must be an integer from 1 to {_MAX_TIMEOUT_MS}")
    deadline = monotonic_ns() + timeout_ms * 1_000_000
    layout = _copy_layout(topology, request)
    deliveries = defaultdict(set)
    for rank, row in enumerate(layout):
        for origin in row:
            if origin.rank != rank:
                deliveries[origin].add(rank)
    if not deliveries:
        plan = Plan(topology, request, (), tuple(tuple(origin.index for origin in row) for row in layout))
        validate(plan)
        return plan

    if max_rounds == 0:
        raise ValueError("no plan fits within 0 rounds; at least one output is remote")
    group_entries = sum(len(group.links) for group in topology.capacity_groups)
    terms = len(deliveries) * (topology.ranks + len(topology.links) + group_entries)
    if terms > _MAX_MODEL_TERMS:
        raise ValueError("exact planning model exceeds its size limit for one round")
    lower, serial = _round_bounds(topology, deliveries)
    requested = serial if max_rounds is None else min(max_rounds, serial)
    if lower > requested:
        raise ValueError(f"no plan fits within {requested} rounds; directed paths require at least {lower}")
    limit = min(requested, _MAX_MODEL_TERMS // terms)
    if lower > limit:
        raise ValueError(f"exact planning model exceeds its size limit before reaching {lower} rounds")
    encoding = _CopyEncoding(topology, deliveries, deadline)
    result = _search(encoding, lower, limit)
    if result is None:
        if limit < requested:
            raise ValueError(f"no plan within {limit} rounds; exact model size limit prevents further search")
        if limit == serial:
            raise RuntimeError("exact solver contradicted the serial transfer upper bound")
        raise ValueError(f"no plan fits within {limit} rounds (unsatisfiable)")

    rounds, model = result
    plan = encoding.materialize(topology, request, layout, model, rounds)
    validate(plan)
    return plan
