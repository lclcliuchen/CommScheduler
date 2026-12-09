# Licensed under the MIT License.

"""Minimum-round placement over a fixed set of directed delivery routes."""

from collections import defaultdict
from itertools import pairwise
from time import monotonic_ns

from .exact import _budget_ms, _ExactUnproved, _search


def _hop_windows(path, limit, work):
    length = len(path.peers) - 1
    work.use(length)
    earliest = -1
    windows = []
    for hop, edge in enumerate(pairwise(path.peers)):
        floor = path.floors[hop] if path.floors else 0
        earliest = max(earliest + 1, floor)
        latest = limit - length + hop
        if earliest > latest:
            return None
        windows.append((edge, earliest, latest))
    return tuple(windows)


def _resources(topology):
    groups = topology.groups_by_link()
    capacities = {}
    uses = {}
    for link in topology.links:
        edge = link.source, link.target
        capacities[edge] = link.capacity
        uses[edge] = (edge, *(group.name for group in groups[edge]))
    capacities.update(
        (group.name, group.capacity) for group in topology.capacity_groups
    )
    return capacities, uses


def _prepare(choices, limit, uses, work):
    active = []
    for routes in choices:
        candidates = []
        for index, path in enumerate(routes):
            work.use(1)
            windows = _hop_windows(path, limit, work)
            if windows is None:
                continue
            # Count the position and precedence terms as well as every
            # participation in a directed/shared per-round capacity formula.
            work.use(
                sum(
                    4 + (last - first + 1) * len(uses[edge])
                    for edge, first, last in windows
                )
            )
            candidates.append((index, windows))
        if not candidates:
            raise ValueError(
                f"no distributed schedule fits within {limit} rounds; a lane has no route that fits"
            )
        active.append(tuple(candidates))
    lower = max(min(windows[-1][1] + 1 for _, windows in routes) for routes in active)
    return tuple(active), lower


class _Encoding:
    def __init__(self, active, capacities, uses, deadline):
        _budget_ms(deadline)
        try:
            import z3
        except ImportError as error:
            raise ValueError(
                "exact distributed planning requires z3-solver; install commscheduler-planner[exact]"
            ) from error

        self.z3 = z3
        self.deadline = deadline
        self.context = z3.Context()
        self.solver = z3.Solver(ctx=self.context)
        self.solver.set(random_seed=0, threads=1)
        self.horizon = z3.Int("distributed_horizon", ctx=self.context)
        self.choices = []
        occupied = defaultdict(list)
        for lane, candidates in enumerate(active):
            branches = []
            for choice, windows in candidates:
                _budget_ms(deadline)
                root = f"distributed_lane_{lane}_route_{choice}"
                selected = z3.Bool(root, ctx=self.context)
                moments = []
                for hop, (edge, first, last) in enumerate(windows):
                    _budget_ms(deadline)
                    moment = z3.Int(f"{root}_hop_{hop}", ctx=self.context)
                    self.solver.add(
                        z3.Implies(
                            selected,
                            z3.And(
                                moment >= first, moment <= last, moment < self.horizon
                            ),
                        )
                    )
                    if moments:
                        self.solver.add(z3.Implies(selected, moments[-1] < moment))
                    for step in range(first, last + 1):
                        _budget_ms(deadline)
                        event = z3.And(selected, moment == step)
                        for resource in uses[edge]:
                            occupied[resource, step].append(event)
                    moments.append(moment)
                branches.append((choice, selected, tuple(moments)))
            self.solver.add(z3.PbEq([(selected, 1) for _, selected, _ in branches], 1))
            self.choices.append(tuple(branches))
        for (resource, _), events in occupied.items():
            _budget_ms(deadline)
            if len(events) > capacities[resource]:
                self.solver.add(z3.AtMost(*events, capacities[resource]))

    def witness(self, rounds):
        self.solver.set(timeout=_budget_ms(self.deadline))
        status = self.solver.check(self.horizon <= rounds)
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
            f"exact distributed planning stopped at {rounds} rounds ({reason}); minimum remains unproved",
        )

    def placements(self, model):
        result = []
        for branches in self.choices:
            _budget_ms(self.deadline)
            index, _, positions = next(
                branch for branch in branches if self.z3.is_true(model.eval(branch[1]))
            )
            result.append(
                (index, tuple(model.eval(position).as_long() for position in positions))
            )
        return tuple(result)


def _solve_routes(topology, choices, maximum, deadline, work):
    if not choices:
        return 0, ()
    work.use(len(choices))
    # After all local template floors, serial use of one route for each
    # lane always fits every positive link and shared capacity constraint.
    floor = max(max(path.floors, default=0) for routes in choices for path in routes)
    serialized = floor + sum(
        min(len(path.peers) - 1 for path in routes) for routes in choices
    )
    limit = min(maximum, serialized)
    capacities, uses = _resources(topology)
    active, lower = _prepare(choices, limit, uses, work)
    encoding = _Encoding(active, capacities, uses, deadline)
    proof = _search(encoding, lower, limit)
    if proof is None:
        if limit == serialized:
            raise RuntimeError(
                "distributed solver contradicted the serial witness bound"
            )
        raise ValueError(
            f"no distributed schedule fits within {limit} rounds (unsatisfiable for the candidate routes)"
        )
    rounds, model = proof
    return rounds, encoding.placements(model)
