# Licensed under the MIT License.

"""Bounded exact repair of the original ordered reduction expressions."""

from collections import Counter, defaultdict
from heapq import heapify, heappop, heappush
from math import inf

from .exact import (
    _MAX_LAYOUT_SLOTS,
    _MAX_MODEL_TERMS,
    _budget_ms,
    _Encoding,
    _ExactUnproved,
)
from .model import Slot, Transfer
from .replan_exact import _materialize


class _Lineage:
    def __init__(self):
        self.ids = {}
        self.operands = []

    def intern(self, key):
        if key not in self.ids:
            self.ids[key] = len(self.operands)
            self.operands.append(() if isinstance(key, Slot) else key)
        return self.ids[key]

    def read(self, plan, prefix, deadline):
        ranks = plan.topology.ranks
        next_slots = [plan.request.input_count(ranks, rank) for rank in range(ranks)]
        if ranks + sum(next_slots) + sum(map(len, plan.outputs)) > _MAX_LAYOUT_SLOTS:
            raise _ExactUnproved(
                "model-limit", "ordered suffix layout exceeds its slot limit"
            )
        values = {}
        for rank, count in enumerate(next_slots):
            _budget_ms(deadline)
            for index in range(count):
                slot = Slot(rank, index)
                values[slot] = self.intern(slot)

        def residents():
            ready = {}
            for slot, value in sorted(values.items()):
                ready.setdefault((value, slot.rank), slot)
            return ready, next_slots.copy()

        prefix_state = residents() if not prefix else None
        for round_index, row in enumerate(plan.rounds, 1):
            _budget_ms(deadline)
            for operation in row:
                value = (
                    values[operation.source]
                    if isinstance(operation, Transfer)
                    else self.intern(
                        tuple(values[source] for source in operation.sources)
                    )
                )
                slot = operation.target
                values[slot] = value
                next_slots[slot.rank] = max(next_slots[slot.rank], slot.index + 1)
            if round_index == prefix:
                prefix_state = residents()

        layout = tuple(
            tuple(values[Slot(rank, index)] for index in row)
            for rank, row in enumerate(plan.outputs)
        )
        return layout, *prefix_state

    def required(self, goals):
        needed = set(goals)
        pending = list(needed)
        while pending:
            for child in self.operands[pending.pop()]:
                if child not in needed:
                    needed.add(child)
                    pending.append(child)
        # A node is interned after its operands, so this is topological order.
        return tuple(sorted(needed))


class _OrderedEncoding(_Encoding):
    def __init__(self, target, goals, payloads, operands, deadline, stored):
        indices = {value: index for index, value in enumerate(payloads)}
        recipes = {
            indices[value]: (tuple(indices[child] for child in operands[value]), ())
            for value in payloads
            if operands[value]
        }
        super().__init__(
            target,
            goals,
            payloads,
            deadline,
            initial=lambda value, rank: (value, rank) in stored,
            recipes=recipes,
        )

    def _add_reduction(self, step, payload, rank, before):
        sources, _ = self.recipes[payload]
        action = self.z3.Bool(f"reduce_{step}_{payload}_{rank}", ctx=self.context)
        self.solver.add(
            self.z3.Implies(
                action,
                self.z3.And(
                    self.z3.Not(before[payload][rank]),
                    *(before[source][rank] for source in sources),
                ),
            )
        )
        return action, (action,) * len(sources)


def _earliest_outputs(target, payloads, operands, stored, goals, deadline):
    outgoing = [[] for _ in range(target.ranks)]
    for link in target.links:
        outgoing[link.source].append(link.target)
    earliest = {}
    local = {}
    for value in payloads:
        _budget_ms(deadline)
        children = operands[value]
        local[value] = frozenset(
            rank
            for rank in range(target.ranks)
            if (value, rank) in stored
            or (children and all(rank in local[c] for c in children))
        )
        ready = []
        for rank in range(target.ranks):
            if (value, rank) in stored:
                ready.append(0)
            elif children:
                before = max(earliest[child][rank] for child in children)
                ready.append(before + 1)
            else:
                ready.append(inf)

        pending = [(step, rank) for rank, step in enumerate(ready) if step < inf]
        heapify(pending)
        while pending:
            step, rank = heappop(pending)
            if ready[rank] != step:
                continue
            for peer in outgoing[rank]:
                if step + 1 < ready[peer]:
                    ready[peer] = step + 1
                    heappush(pending, (step + 1, peer))
        earliest[value] = ready

    minimum_rounds = max(
        earliest[value][rank] for value, ranks in goals.items() for rank in ranks
    )
    if minimum_rounds == inf:
        raise _ExactUnproved(
            "lineage-unreachable", "an ordered output cannot reach its rank"
        )
    # Without an incoming transfer a rank can only use its local expression
    # closure. Every affected output rank needs at least one incoming send.
    minimum_sends = len(
        {rank for value, ranks in goals.items() for rank in ranks - local[value]}
    )
    return minimum_sends, minimum_rounds


def _search(encoding, cap, horizon, reductions, terms, minimum_sends, earliest):
    max_model_rounds = _MAX_MODEL_TERMS // terms

    def try_rounds(rounds, sends):
        if rounds > max_model_rounds:
            raise _ExactUnproved(
                "model-limit",
                "ordered suffix exceeds the model limit for a complete proof",
            )
        return encoding.witness(rounds, max_transfers=sends)

    def find(sends):
        # Each successful operation creates a new resident value. Serializing
        # that many operations gives a complete horizon under this send cap.
        limit = min(horizon, sends + reductions)
        rounds = earliest
        while rounds <= limit:
            model = try_rounds(rounds, sends)
            if model is not None:
                actual = sum(
                    len(sources) == 1
                    for row in encoding._needed_publications(model, rounds)
                    for _, sources in row
                )
                return actual, rounds, model
            if rounds == limit:
                return None
            bound = min(limit, max_model_rounds) if rounds < max_model_rounds else limit
            rounds = min(bound, max(rounds + 1, 2 * rounds))
        return None

    best = find(cap)
    if best is None:
        raise _ExactUnproved(
            "suffix-budget",
            f"no ordered suffix fits within {cap} suffix transfers and {horizon} suffix rounds",
        )

    lower, upper = minimum_sends, best[0]
    while lower < upper:
        middle = (lower + upper) // 2
        witness = find(middle)
        if witness is None:
            lower = middle + 1
        else:
            upper, best = witness[0], witness

    transfers = upper
    lower, upper = earliest, best[1]
    model = best[2]
    while lower < upper:
        middle = (lower + upper) // 2
        witness = try_rounds(middle, transfers)
        if witness is None:
            lower = middle + 1
        else:
            upper, model = middle, witness
    return transfers, upper, model


def _optimize_ordered_suffix(
    plan, target, prefix, *, transfer_cap, max_rounds, deadline
):
    graph = _Lineage()
    layout, stored, next_slots = graph.read(plan, prefix, deadline)
    goals = defaultdict(set)
    for rank, row in enumerate(layout):
        for value in row:
            if (value, rank) not in stored:
                goals[value].add(rank)

    encoding = model = None
    transfers = rounds = 0
    if goals:
        payloads = graph.required(goals)
        residents = Counter(value for value, _ in stored)
        missing = {value: target.ranks - residents[value] for value in payloads}
        reductions = sum(missing[value] for value in payloads if graph.operands[value])
        cap = min(transfer_cap, sum(missing.values()))
        horizon = cap + reductions
        if max_rounds is not None:
            horizon = min(horizon, max_rounds - prefix)
        if horizon <= 0:
            raise _ExactUnproved(
                "round-budget", "no rounds remain for the required ordered suffix"
            )
        width = (
            target.ranks
            + len(target.links)
            + sum(len(group.links) for group in target.capacity_groups)
        )
        terms = width * len(payloads) + target.ranks * sum(
            1 + len(graph.operands[value])
            for value in payloads
            if graph.operands[value]
        )
        if terms > _MAX_MODEL_TERMS:
            raise _ExactUnproved(
                "model-limit",
                "ordered suffix model exceeds its size limit for one round",
            )
        minimum_sends, earliest = _earliest_outputs(
            target, payloads, graph.operands, stored, goals, deadline
        )
        if minimum_sends > cap:
            raise _ExactUnproved(
                "extra-transfer-budget",
                f"ordered suffix needs at least {minimum_sends} transfers",
            )
        encoding = _OrderedEncoding(
            target, goals, payloads, graph.operands, deadline, stored
        )
        transfers, rounds, model = _search(
            encoding, cap, horizon, reductions, terms, minimum_sends, earliest
        )

    repaired = _materialize(
        plan,
        target,
        layout,
        prefix,
        stored,
        next_slots,
        encoding,
        model,
        transfers,
        rounds,
    )
    if graph.read(repaired[0], 0, deadline)[0] != layout:
        raise RuntimeError(
            "ordered suffix witness changed an output reduction expression"
        )
    return repaired
