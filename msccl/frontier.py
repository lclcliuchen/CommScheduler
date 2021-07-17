# Licensed under the MIT License.

"""Prove round and transfer tradeoffs for a fixed collective and topology."""

from dataclasses import dataclass

from . import exact
from .check import validate
from .model import CustomRequest, Plan, Request, Topology


@dataclass(frozen=True, slots=True)
class ParetoPoint:
    """A validated plan and its two minimized objectives."""

    rounds: int
    transfers: int
    plan: Plan


@dataclass(frozen=True, slots=True)
class ParetoFrontier:
    """The proven prefix of a frontier, ordered by increasing round count."""

    points: tuple[ParetoPoint, ...]
    max_rounds: int
    proven_through: int
    termination: str
    detail: str | None = None

    @property
    def complete(self) -> bool:
        return self.proven_through == self.max_rounds


def _transfer_floor(topology, goals, deadline):
    outgoing = [[] for _ in range(topology.ranks)]
    for link in topology.links:
        outgoing[link.source].append(link.target)
    deliveries = 0
    remote_receivers = set()
    copy_bounds = {}
    for payload, targets in goals.items():
        exact._budget_ms(deadline)
        remote_receivers.update(
            target
            for target in targets
            if any(origin.rank != target for origin in payload)
        )
        if len(payload) != 1:
            continue
        root = payload[0].rank
        required = frozenset(targets) | {root}
        key = root, required
        if key not in copy_bounds:
            induced = {
                rank: tuple(peer for peer in outgoing[rank] if peer in required)
                for rank in required
            }
            # Every destination needs its own received copy. If the root
            # cannot reach them in the induced graph, a relay needs one too.
            relay = len(exact._distances(root, induced)) < len(required)
            copy_bounds[key] = len(required) - 1 + relay
        deliveries += copy_bounds[key]
    # One aggregate send may carry several contributors, so receiver demand
    # and singleton demand are independent lower bounds.
    return max(deliveries, len(remote_receivers))


def _point(encoding, problem, model, rounds, lower, cap):
    encoding._remaining_ms()
    plan = encoding.materialize(*problem, model, rounds)
    stats = validate(plan)
    encoding._remaining_ms()
    if (
        not all(plan.rounds)
        or stats.transfers < lower
        or (cap is not None and stats.transfers > cap)
    ):
        raise RuntimeError("exact frontier solver contradicted the proven bounds")
    return ParetoPoint(stats.rounds, stats.transfers, plan)


def _minimize_transfers(encoding, problem, model, rounds, floor, cap):
    point = _point(encoding, problem, model, rounds, floor, cap)
    lower = floor
    while lower < point.transfers:
        probe = (lower + point.transfers) // 2
        witness = encoding.witness(rounds, max_transfers=probe)
        if witness is None:
            lower = probe + 1
        else:
            point = _point(encoding, problem, witness, rounds, lower, probe)
    return point


def compile_pareto_frontier(
    topology: Topology,
    request: Request | CustomRequest,
    *,
    max_rounds: int,
    timeout_ms: int,
) -> ParetoFrontier:
    """Prove the nondominated abstract rounds and link-chunk counts.

    The topology, request, and chunking stay fixed. Each transfer counts once
    per directed link it crosses. Values are identified by their contributors
    and can be retained, allowing the first publication to serve later uses.
    Each point improves on the lowest transfer count at all earlier horizons.
    An interrupted search returns only the horizons whose frontier is proved.
    """
    if not isinstance(topology, Topology) or not isinstance(
        request, (Request, CustomRequest)
    ):
        raise ValueError("exact frontier requires a Topology and a collective request")
    if type(max_rounds) is not int or max_rounds < 0:
        raise ValueError("max_rounds must be a nonnegative integer")
    deadline = exact._exact_deadline(timeout_ms)
    request.check_ranks(topology.ranks)
    try:
        layout = exact._output_origins(topology, request)
    except exact._ExactUnproved as error:
        return ParetoFrontier((), max_rounds, -1, error.reason, str(error))
    goals = exact._remote_goals(layout)
    if not goals:
        point = ParetoPoint(0, 0, exact._local_plan(topology, request, layout))
        return ParetoFrontier((point,), max_rounds, max_rounds, "trivial")
    if max_rounds == 0:
        return ParetoFrontier((), 0, 0, "round-bound")

    points = []
    proven = 0
    try:
        path_lower, _, cut = exact._bounds_for_search(topology, goals, layout, deadline)
        lower = max(path_lower, cut.rounds if cut is not None else 0)
        proven = min(lower - 1, max_rounds)
        if lower > max_rounds:
            return ParetoFrontier((), max_rounds, max_rounds, "round-bound")
        payloads, terms = exact._payloads_and_terms(topology, goals, deadline=deadline)
        # A useful provenance value is published at most once per rank.
        # All inputs start present, and unused rounds can be removed.
        publications = topology.ranks * len(payloads) - sum(
            len(payload) == 1 for payload in payloads
        )
        horizon = min(max_rounds, publications)
        limit = min(horizon, exact._MAX_MODEL_TERMS // terms)
        if lower <= limit:
            floor = _transfer_floor(topology, goals, deadline)
            if cut is not None:
                floor = max(floor, cut.transfers)
            encoding = exact._Encoding(topology, goals, payloads, deadline)
            problem = (topology, request, layout)
            for rounds in range(lower, limit + 1):
                cap = points[-1].transfers - 1 if points else None
                model = encoding.witness(rounds, max_transfers=cap)
                if model is not None:
                    points.append(
                        _minimize_transfers(
                            encoding, problem, model, rounds, floor, cap
                        )
                    )
                    if points[-1].transfers == floor:
                        return ParetoFrontier(
                            tuple(points), max_rounds, max_rounds, "transfer-floor"
                        )
                proven = rounds
        if limit < horizon:
            return ParetoFrontier(
                tuple(points),
                max_rounds,
                proven,
                "model-limit",
                f"the exact model size limit prevents exploring beyond {limit} rounds",
            )
    except exact._UnreachableOutput as error:
        return ParetoFrontier((), max_rounds, max_rounds, "unreachable", str(error))
    except exact._ExactUnproved as error:
        return ParetoFrontier(
            tuple(points), max_rounds, proven, error.reason, str(error)
        )

    reason = "publication-bound" if horizon < max_rounds else "round-bound"
    return ParetoFrontier(tuple(points), max_rounds, max_rounds, reason)
