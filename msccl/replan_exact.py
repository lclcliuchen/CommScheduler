# Licensed under the MIT License.

"""Prove a minimum-copy suffix after an unchanged plan prefix."""

from collections import Counter, defaultdict
from dataclasses import dataclass

from .bounds import _distances
from .check import validate
from .exact import (
    _MAX_MODEL_TERMS,
    _budget_ms,
    _Encoding,
    _ExactUnproved,
    _output_origins,
    _payloads_and_terms,
)
from .model import Plan, Reduce, Slot, Transfer


@dataclass(frozen=True, slots=True)
class ReplanProof:
    """Minimum suffix sends, then rounds, and concrete reads of prefix slots."""

    suffix_transfers: int
    suffix_rounds: int
    used_prefix_slots: tuple[Slot, ...]


class _SeededEncoding(_Encoding):
    """Use actual resident copies instead of a schedule's initial rank layout."""

    def __init__(self, topology, goals, payloads, deadline, copies):
        super().__init__(
            topology,
            goals,
            payloads,
            deadline,
            initial=lambda payload, rank: (payload, rank) in copies,
        )


def _find_copies(plan, layout, prefix, deadline):
    originals = {payload[0] for row in layout for payload in row}
    origins = {original: original for original in originals}
    next_slots = [
        plan.request.input_count(plan.topology.ranks, rank)
        for rank in range(plan.topology.ranks)
    ]
    for operations in plan.rounds[:prefix]:
        _budget_ms(deadline)
        for operation in operations:
            slot = operation.target
            next_slots[slot.rank] = max(next_slots[slot.rank], slot.index + 1)
            if isinstance(operation, Transfer) and operation.source in origins:
                origins[slot] = origins[operation.source]
    stored = {}
    for slot, origin in sorted(origins.items()):
        # Verified copies of the same singleton may alias in a result. The
        # lowest actual resident slot is a deterministic representative.
        stored.setdefault(((origin,), slot.rank), slot)
    return stored, next_slots


def _lower_bounds(topology, goals, stored, deadline):
    outgoing = [[] for _ in range(topology.ranks + 1)]
    capacities = {}
    for link in topology.links:
        outgoing[link.source].append(link.target)
        capacities[link.source, link.target] = link.capacity
    # A virtual source connects every resident copy, so a path beginning
    # there is one hop longer than the corresponding physical dependency.
    ready = defaultdict(list)
    for origin, rank in stored:
        ready[origin].append(rank)
    sends = earliest = 0
    for payload, ranks in goals.items():
        _budget_ms(deadline)
        outgoing[-1] = ready[payload]
        paths = _distances(topology.ranks, outgoing)
        longest = max(paths[rank] - 1 for rank in ranks)
        sends += max(len(ranks), longest)
        earliest = max(earliest, longest)
    # Each capacity group limits its own links and leaves all others
    # independently bounded by their link capacities.
    capacity = sum(capacities.values())
    round_width = min(
        capacity,
        min(
            (
                capacity
                - sum(capacities[edge] for edge in group.links)
                + group.capacity
                for group in topology.capacity_groups
            ),
            default=capacity,
        ),
    )
    return sends, earliest, round_width


def _minimum(encoding, transfers, horizon, bounds):
    minimum, earliest, round_width = bounds

    def rounds_for(sends):
        return max(earliest, (sends + round_width - 1) // round_width)

    def transfer_probe(cap):
        return encoding.witness(min(horizon, cap), max_transfers=cap)

    soonest = rounds_for(minimum)
    if soonest <= horizon:
        proof = encoding.witness(soonest, max_transfers=minimum)
        if proof is not None:
            return minimum, soonest, proof

    best = transfer_probe(transfers)
    if best is None:
        raise _ExactUnproved(
            "suffix-budget",
            f"no copy suffix fits within {transfers} suffix transfers and {horizon} suffix rounds",
        )
    lower, upper = minimum, transfers
    while lower < upper:
        middle = (lower + upper) // 2
        witness = transfer_probe(middle)
        if witness is None:
            lower = middle + 1
        else:
            upper, best = middle, witness

    transfers = upper
    lower, upper = rounds_for(transfers), min(horizon, transfers)
    while lower < upper:
        middle = (lower + upper) // 2
        witness = encoding.witness(middle, max_transfers=transfers)
        if witness is None:
            lower = middle + 1
        else:
            upper, best = middle, witness
    return transfers, upper, best


def _materialize(
    plan,
    target,
    layout,
    prefix,
    stored,
    next_slots,
    encoding,
    model,
    transfers,
    suffix_rounds,
):
    rounds = list(plan.rounds[:prefix])
    prior_targets = {operation.target for row in rounds for operation in row}
    used = set()
    suffix_sends = 0
    if encoding is not None:
        for publications in encoding._needed_publications(model, suffix_rounds):
            step = []
            incoming = {}
            for (payload, rank), sources in publications:
                slot = Slot(rank, next_slots[rank])
                next_slots[rank] += 1
                operands = tuple(
                    stored[encoding.payloads[source], sender]
                    for source, sender in sources
                )
                used.update(prior_targets.intersection(operands))
                if len(operands) == 1:
                    step.append(Transfer(operands[0], slot))
                    suffix_sends += 1
                else:
                    step.append(Reduce(operands, slot))
                incoming[encoding.payloads[payload], rank] = slot
            stored.update(incoming)
            rounds.append(tuple(step))
    if suffix_sends != transfers:
        raise RuntimeError("exact suffix witness changed its proved transfer count")

    outputs = []
    for rank, row in enumerate(layout):
        slots = tuple(stored[payload, rank] for payload in row)
        used.update(slot for slot in slots if slot in prior_targets)
        outputs.append(tuple(slot.index for slot in slots))
    result = Plan(target, plan.request, tuple(rounds), tuple(outputs))
    validate(result)
    return result, ReplanProof(transfers, suffix_rounds, tuple(sorted(used)))


def _optimize_copy_suffix(plan, target, prefix, *, transfer_cap, max_rounds, deadline):
    _budget_ms(deadline)
    layout = _output_origins(target, plan.request)
    if any(len(payload) != 1 for row in layout for payload in row):
        raise _ExactUnproved(
            "suffix-unsupported",
            "exact suffix planning requires copy-only output provenance",
        )
    stored, next_slots = _find_copies(plan, layout, prefix, deadline)
    goals = defaultdict(set)
    for rank, row in enumerate(layout):
        for payload in row:
            if (payload, rank) not in stored:
                goals[payload].add(rank)
    if not goals:
        return _materialize(
            plan,
            target,
            layout,
            prefix,
            stored,
            next_slots,
            None,
            None,
            0,
            0,
        )

    known = Counter(origin for origin, _ in stored)
    # An optimal copy schedule needs at most one delivery of a payload to a
    # previously unoccupied rank. Any such schedule can serialize its sends
    # in that many rounds, so the finite horizon is complete for this cap.
    maximum = sum(target.ranks - known[payload] for payload in goals)
    transfers = min(transfer_cap, maximum)
    horizon = transfers if max_rounds is None else min(transfers, max_rounds - prefix)
    if horizon <= 0:
        if not transfers:
            raise _ExactUnproved("extra-transfer-budget", "no copy transfers remain")
        raise _ExactUnproved(
            "round-budget", "no rounds remain for the required copy suffix"
        )

    payloads, terms = _payloads_and_terms(target, goals, deadline=deadline)
    if horizon * terms > _MAX_MODEL_TERMS:
        raise _ExactUnproved(
            "model-limit",
            "exact copy suffix exceeds the model limit for a complete proof",
        )
    bounds = _lower_bounds(target, goals, stored, deadline)
    if bounds[0] > transfers:
        raise _ExactUnproved(
            "extra-transfer-budget", f"copy suffix needs at least {bounds[0]} transfers"
        )
    encoding = _SeededEncoding(target, goals, payloads, deadline, stored)
    transfers, rounds, model = _minimum(encoding, transfers, horizon, bounds)
    return _materialize(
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
