# Licensed under the MIT License.

"""Minimum-round copy and sum scheduling with exact input provenance."""

from collections import defaultdict
from itertools import combinations
from time import monotonic_ns

from .bounds import _best_cuts, _distances, _Work
from .check import validate
from .model import Plan, Reduce, Slot, Transfer
from .provenance import output_count, output_rows

DEFAULT_EXACT_TIMEOUT_MS = 10_000
_MAX_TIMEOUT_MS = (1 << 31) - 1
_MAX_LAYOUT_SLOTS = 100_000
_MAX_MODEL_TERMS = 100_000
_CUT_WORK_ITEMS = 25_000


class _ExactUnproved(ValueError):
    def __init__(self, reason, message):
        super().__init__(message)
        self.reason = reason


class _UnreachableOutput(ValueError):
    pass


def _exact_deadline(timeout_ms):
    if type(timeout_ms) is not int or not 1 <= timeout_ms <= _MAX_TIMEOUT_MS:
        raise ValueError(f"timeout_ms must be an integer from 1 to {_MAX_TIMEOUT_MS}")
    return monotonic_ns() + timeout_ms * 1_000_000


def _budget_ms(deadline):
    remaining = deadline - monotonic_ns()
    if remaining <= 0:
        raise _ExactUnproved(
            "timeout", "exact planning timed out before establishing a minimum"
        )
    return min(_MAX_TIMEOUT_MS, (remaining + 999_999) // 1_000_000)


def _output_origins(topology, request):
    ranks = topology.ranks
    if ranks > _MAX_LAYOUT_SLOTS:
        raise _ExactUnproved(
            "model-limit",
            f"exact planning layout exceeds {_MAX_LAYOUT_SLOTS} rank and slot entries",
        )
    input_counts = tuple(request.input_count(ranks, rank) for rank in range(ranks))
    if ranks + sum(input_counts) + output_count(request, ranks) > _MAX_LAYOUT_SLOTS:
        raise _ExactUnproved(
            "model-limit",
            f"exact planning layout exceeds {_MAX_LAYOUT_SLOTS} rank and slot entries",
        )

    return output_rows(topology, request)


def _remote_goals(layout):
    goals = defaultdict(set)
    for rank, row in enumerate(layout):
        for payload in row:
            if len(payload) > 1 or payload[0].rank != rank:
                goals[payload].add(rank)
    return goals


def _local_plan(topology, request, layout):
    plan = Plan(
        topology,
        request,
        (),
        tuple(tuple(payload[0].index for payload in row) for row in layout),
    )
    validate(plan)
    return plan


def _publication_limit(topology, payloads):
    """Bound nonempty rounds by possible first publications after input setup."""
    return topology.ranks * len(payloads) - sum(
        len(payload) == 1 for payload in payloads
    )


def _round_bounds(topology, goals, *, deadline):
    outgoing = [[] for _ in range(topology.ranks)]
    for link in topology.links:
        outgoing[link.source].append(link.target)
    roots = {origin.rank for payload in goals for origin in payload}
    distances = {}
    for rank in sorted(roots):
        _budget_ms(deadline)
        distances[rank] = _distances(rank, outgoing)
    remote_origins = set()
    lower = upper = 0
    for payload, targets in goals.items():
        _budget_ms(deadline)
        combining = len(payload) > 1
        for origin in payload:
            reachable = distances[origin.rank]
            missing = sorted(targets - reachable.keys())
            if missing:
                raise _UnreachableOutput(
                    f"rank {origin.rank} cannot reach requested output ranks {missing}"
                )
            # Every contribution of a sum passes through at least one local
            # reduction as well as any links needed to reach the destination.
            lower = max(lower, max(reachable[rank] for rank in targets) + combining)
            if targets - {origin.rank}:
                remote_origins.add(origin)
        if combining:
            upper += len(targets)
    # Serialize the multicast of every required singleton, then form the sums
    # at their destinations. This respects every directed and shared capacity.
    upper += sum(len(distances[origin.rank]) - 1 for origin in remote_origins)
    return lower, upper


def _bounds_for_search(topology, goals, layout, deadline):
    lower, serial = _round_bounds(topology, goals, deadline=deadline)
    now = monotonic_ns()
    # Keep optional cut enumeration within a small share of the solver budget.
    cut_deadline = now + min(10_000_000, (deadline - now) // 10)
    cut, _, _, status = _best_cuts(
        topology, layout, _Work(_CUT_WORK_ITEMS, deadline=cut_deadline)
    )
    if status == "unreachable":
        raise RuntimeError("capacity cut contradicted the reachable dependency graph")
    return lower, serial, cut


def _payloads_and_terms(topology, goals, *, deadline=None):
    """Enumerate useful partial sums and charge for the time-expanded model."""
    width = (
        topology.ranks
        + len(topology.links)
        + sum(len(group.links) for group in topology.capacity_groups)
    )
    payloads = set()
    terms = 0
    for payload in goals:
        if deadline is not None:
            _budget_ms(deadline)
        # Every nonempty subset can be produced, retained, copied, or reduced.
        # Check the lower estimate before enumerating an oversized powerset.
        if ((1 << len(payload)) - 1) * width > _MAX_MODEL_TERMS:
            raise _ExactUnproved(
                "model-limit",
                "exact planning model exceeds its size limit for one round",
            )
        for size in range(1, len(payload) + 1):
            if deadline is not None:
                _budget_ms(deadline)
            terms_per_payload = width
            if size > 1:
                choices = (1 << size) - 2
                memberships = size * ((1 << (size - 1)) - 1)
                terms_per_payload += topology.ranks * (1 + choices + memberships)
            for partial in combinations(payload, size):
                if partial not in payloads:
                    terms += terms_per_payload
                    if terms > _MAX_MODEL_TERMS:
                        raise _ExactUnproved(
                            "model-limit",
                            "exact planning model exceeds its size limit for one round",
                        )
                    payloads.add(partial)
    return tuple(sorted(payloads)), terms


def _reduction_inputs(payloads, index):
    """For each payload, index its proper parts and the parts covering each contributor."""
    recipes = {}
    for payload_id, payload in enumerate(payloads):
        if len(payload) == 1:
            continue
        parts = tuple(
            part
            for size in range(1, len(payload))
            for part in combinations(payload, size)
        )
        coverage = {origin: [] for origin in payload}
        for part_id, part in enumerate(parts):
            for origin in part:
                coverage[origin].append(part_id)
        recipes[payload_id] = (
            tuple(index[part] for part in parts),
            tuple(coverage.values()),
        )
    return recipes


class _Encoding:
    def __init__(
        self,
        topology,
        goals,
        payloads,
        deadline,
        *,
        initial=None,
        recipes=None,
        can_send=None,
        windows=None,
        max_reductions_per_rank=None,
    ):
        try:
            import z3
        except ImportError as error:
            raise ValueError(
                "exact routing requires z3-solver; install commscheduler-planner[exact]"
            ) from error

        self.z3 = z3
        self.context = z3.Context()
        self.solver = z3.Solver(ctx=self.context)
        self.solver.set(random_seed=0, threads=1)
        self.deadline = deadline
        self.links = topology.links
        self.payloads = payloads
        self.windows = windows
        self.max_reductions_per_rank = max_reductions_per_rank
        self.allowed_sends = (
            tuple(
                tuple(can_send(payload, link) for payload in payloads)
                for link in self.links
            )
            if can_send is not None
            else ((True,) * len(payloads),) * len(self.links)
        )
        self.index = {payload: index for index, payload in enumerate(payloads)}
        self.goals = tuple(
            (self.index[payload], rank)
            for payload in sorted(goals)
            for rank in sorted(goals[payload])
        )
        self.recipes = (
            _reduction_inputs(payloads, self.index) if recipes is None else recipes
        )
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
        self.reductions = []
        self.available = [
            tuple(
                tuple(
                    z3.BoolVal(
                        initial(payload, rank)
                        if initial is not None
                        else len(payload) == 1 and rank == payload[0].rank,
                        ctx=self.context,
                    )
                    for rank in range(topology.ranks)
                )
                for payload in self.payloads
            )
        ]

    def _remaining_ms(self):
        return _budget_ms(self.deadline)

    def _limit(self, terms, capacity):
        if len(terms) > capacity:
            self.solver.add(self.z3.AtMost(*terms, capacity))

    def _add_reduction(self, step, payload, rank, before):
        z3 = self.z3
        inputs, coverage = self.recipes[payload]
        action = z3.Bool(f"reduce_{step}_{payload}_{rank}", ctx=self.context)
        parts = tuple(
            z3.Bool(f"part_{step}_{payload}_{rank}_{source}", ctx=self.context)
            for source in inputs
        )
        self.solver.add(z3.Implies(action, z3.Not(before[payload][rank])))
        for source, chosen in zip(inputs, parts, strict=True):
            self.solver.add(z3.Implies(chosen, z3.And(action, before[source][rank])))
        for alternatives in coverage:
            # A partition covers every input exactly once. Several smaller
            # partial sums may be operands, but overlapping ones cannot be.
            self.solver.add(
                z3.Implies(
                    action, z3.PbEq([(parts[index], 1) for index in alternatives], 1)
                )
            )
        return action, parts

    def _append_round(self):
        z3 = self.z3
        step = len(self.sends)
        before = self.available[-1]
        active = (
            tuple(begin <= step < end for begin, end in self.windows)
            if self.windows is not None
            else None
        )
        sends = []
        forbidden = z3.BoolVal(False, ctx=self.context)
        for edge, (link, allowed) in enumerate(
            zip(self.links, self.allowed_sends, strict=True)
        ):
            self._remaining_ms()
            enabled = (
                allowed
                if active is None
                else tuple(a and b for a, b in zip(allowed, active, strict=True))
            )
            moves = tuple(
                z3.Bool(f"send_{step}_{edge}_{i}", ctx=self.context)
                if permitted
                else forbidden
                for i, permitted in enumerate(enabled)
            )
            sends.append(moves)
            self._limit(moves, link.capacity)
            for i, move in enumerate(moves):
                if not enabled[i]:
                    continue
                self.solver.add(
                    z3.Implies(
                        move,
                        z3.And(before[i][link.source], z3.Not(before[i][link.target])),
                    )
                )
        for capacity, edges in self.groups:
            self._remaining_ms()
            self._limit(tuple(move for edge in edges for move in sends[edge]), capacity)

        after = []
        reductions = []
        rank_reductions = (
            [[] for _ in self.incoming]
            if self.max_reductions_per_rank is not None
            else None
        )
        for payload, earlier in enumerate(before):
            self._remaining_ms()
            row = []
            for rank, incoming in enumerate(self.incoming):
                producers = tuple(sends[edge][payload] for edge in incoming)
                if payload in self.recipes and (active is None or active[payload]):
                    action, parts = self._add_reduction(step, payload, rank, before)
                    reductions.append((payload, rank, action, parts))
                    if rank_reductions is not None:
                        rank_reductions[rank].append(action)
                    producers += (action,)
                # A rank keeps the first value for each set of contributors.
                # Further producers of the same value cannot improve the schedule.
                self._limit(producers, 1)
                present = z3.Bool(f"have_{step + 1}_{payload}_{rank}", ctx=self.context)
                self.solver.add(present == z3.Or(earlier[rank], *producers))
                row.append(present)
            after.append(tuple(row))
        if rank_reductions is not None:
            for actions in rank_reductions:
                self._limit(actions, self.max_reductions_per_rank)
        self.sends.append(tuple(sends))
        self.reductions.append(tuple(reductions))
        self.available.append(tuple(after))

    def _goals_at(self, rounds):
        while len(self.sends) < rounds:
            self._append_round()
        return [self.available[rounds][origin][rank] for origin, rank in self.goals]

    def _query(self, conditions, description):
        self.solver.set(timeout=self._remaining_ms())
        status = self.solver.check(*conditions)
        if status == self.z3.sat:
            return self.solver.model()
        if status == self.z3.unsat:
            return None
        reason = self.solver.reason_unknown()
        kind = (
            "timeout"
            if reason == "timeout" or monotonic_ns() >= self.deadline
            else "solver-unknown"
        )
        raise _ExactUnproved(
            kind,
            f"exact planning stopped at {description} ({reason}); minimum remains unproved",
        )

    def witness(self, rounds, *, max_transfers=None):
        goals = self._goals_at(rounds)
        if max_transfers is not None:
            self._remaining_ms()
            moves = [
                flag for step in self.sends[:rounds] for edge in step for flag in edge
            ]
            if len(moves) > max_transfers:
                goals.append(self.z3.AtMost(*moves, max_transfers))
        return self._query(goals, f"{rounds} rounds")

    def _needed_publications(self, model, rounds):
        def is_chosen(flag):
            return self.z3.is_true(model.eval(flag, model_completion=True))

        publications = []
        for sends, reductions in zip(
            self.sends[:rounds], self.reductions[:rounds], strict=True
        ):
            produced = []
            for link, moves in zip(self.links, sends, strict=True):
                for payload, move in enumerate(moves):
                    if is_chosen(move):
                        produced.append(
                            ((payload, link.target), ((payload, link.source),))
                        )
            for payload, rank, action, parts in reductions:
                if is_chosen(action):
                    operands, _ = self.recipes[payload]
                    sources = tuple(
                        (source, rank)
                        for source, chosen in zip(operands, parts, strict=True)
                        if is_chosen(chosen)
                    )
                    produced.append(((payload, rank), sources))
            publications.append(produced)

        # A satisfying assignment may include optional work. Keep only the
        # dependencies of requested outputs before assigning real storage slots.
        needed = set(self.goals)
        necessary = []
        for produced in reversed(publications):
            step = [
                (target, sources) for target, sources in produced if target in needed
            ]
            needed.update(source for _, sources in step for source in sources)
            necessary.append(step)
        return reversed(necessary)

    def materialize(self, topology, request, layout, model, rounds):
        next_slots = [
            request.input_count(topology.ranks, rank) for rank in range(topology.ranks)
        ]
        stored = {
            (payload_id, payload[0].rank): payload[0]
            for payload_id, payload in enumerate(self.payloads)
            if len(payload) == 1
        }
        schedule = []
        for step in self._needed_publications(model, rounds):
            operations = []
            incoming = {}
            for target, sources in step:
                _, rank = target
                slot = Slot(rank, next_slots[rank])
                next_slots[rank] += 1
                operands = tuple(stored[source] for source in sources)
                operation = (
                    Transfer(operands[0], slot)
                    if len(operands) == 1
                    else Reduce(operands, slot)
                )
                operations.append(operation)
                incoming[target] = slot
            stored.update(incoming)
            schedule.append(tuple(operations))
        outputs = tuple(
            tuple(
                payload[0].index
                if len(payload) == 1 and payload[0].rank == rank
                else stored[(self.index[payload], rank)].index
                for payload in row
            )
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
    deadline = _exact_deadline(timeout_ms)
    layout = _output_origins(topology, request)
    goals = _remote_goals(layout)
    if not goals:
        return _local_plan(topology, request, layout)

    if max_rounds == 0:
        raise ValueError(
            "no plan fits within 0 rounds; an output requires transfer or reduction"
        )
    path_lower, serial, cut = _bounds_for_search(topology, goals, layout, deadline)
    lower = max(path_lower, cut.rounds if cut is not None else 0)
    requested = serial if max_rounds is None else min(max_rounds, serial)
    if lower > requested:
        if lower > path_lower:
            source = "directed cut capacity constraints"
        elif any(len(payload) > 1 for payload in goals):
            source = "paths and local reductions"
        else:
            source = "directed paths"
        raise ValueError(
            f"no plan fits within {requested} rounds; {source} require at least {lower}"
        )
    payloads, terms = _payloads_and_terms(topology, goals, deadline=deadline)
    limit = min(requested, _MAX_MODEL_TERMS // terms)
    if lower > limit:
        raise ValueError(
            f"exact planning model exceeds its size limit before reaching {lower} rounds"
        )
    encoding = _Encoding(topology, goals, payloads, deadline)
    result = _search(encoding, lower, limit)
    if result is None:
        if limit < requested:
            raise ValueError(
                f"no plan within {limit} rounds; exact model size limit prevents further search"
            )
        if limit == serial:
            raise RuntimeError(
                "exact solver contradicted the serialized schedule upper bound"
            )
        raise ValueError(f"no plan fits within {limit} rounds (unsatisfiable)")

    rounds, model = result
    plan = encoding.materialize(topology, request, layout, model, rounds)
    validate(plan)
    return plan
