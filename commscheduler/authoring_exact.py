# Licensed under the MIT License.

"""Exact round placement for authored communication and local operations."""

from collections import defaultdict
from time import monotonic_ns

from .exact import _MAX_TIMEOUT_MS, DEFAULT_EXACT_TIMEOUT_MS, _ExactUnproved, _search

_MAX_MODEL_TERMS = 100_000


def _remaining_ms(deadline):
    remaining = deadline - monotonic_ns()
    if remaining <= 0:
        raise _ExactUnproved(
            "timeout", "exact authoring timed out before establishing a minimum"
        )
    return min(_MAX_TIMEOUT_MS, (remaining + 999_999) // 1_000_000)


def _earliest(graph, order, pins):
    result = {}
    for name in order:
        ready = max((result[parent] + 1 for parent in graph[name]), default=0)
        result[name] = max(pins.get(name, 0), ready)
    return result


def _charge_model(graph, users):
    terms = (
        1
        + sum(3 + len(parents) for parents in graph.values())
        + sum(map(len, users.values()))
    )
    for resource, operations in users.items():
        size, capacity = len(operations), resource.capacity
        if size <= capacity:
            continue
        active = size - capacity
        # Count all pairwise equality terms even when the solver can
        # represent a capacity-one resource with a single Distinct formula.
        terms += active + active * (size + capacity - 1) // 2
    if terms > _MAX_MODEL_TERMS:
        raise _ExactUnproved(
            "model-limit",
            f"exact authoring model exceeds {_MAX_MODEL_TERMS} estimated terms; minimum remains unproved",
        )
    return terms


class _Encoding:
    def __init__(self, graph, earliest, latest, users, deadline):
        _remaining_ms(deadline)
        try:
            import z3
        except ImportError as error:
            raise ValueError(
                "exact authoring requires z3-solver; install commscheduler-planner[exact]"
            ) from error

        self.z3 = z3
        self.deadline = deadline
        self.context = z3.Context()
        self.solver = z3.Solver(ctx=self.context)
        self.solver.set(random_seed=0, threads=1)
        self.finish = z3.Int("authored_horizon", ctx=self.context)
        self.variables = {}
        for index, name in enumerate(graph):
            _remaining_ms(deadline)
            self.variables[name] = z3.Int(
                f"authored_operation_{index}", ctx=self.context
            )
        for name, variable in self.variables.items():
            _remaining_ms(deadline)
            self.solver.add(
                variable >= earliest[name],
                variable <= latest[name],
                variable < self.finish,
            )
            self.solver.add(
                *(self.variables[parent] < variable for parent in graph[name])
            )
        for resource, operations in users.items():
            variables = tuple(self.variables[name] for name in operations)
            self._capacity(variables, resource.capacity)

    def _capacity(self, variables, capacity):
        if len(variables) <= capacity:
            return
        if capacity == 1:
            _remaining_ms(self.deadline)
            self.solver.add(self.z3.Distinct(*variables))
            return
        # Any overfull round contains a first declared operation. Limit the
        # number of later operations assigned to that same round.
        for index, anchor in enumerate(variables[:-capacity]):
            _remaining_ms(self.deadline)
            same_round = [anchor == other for other in variables[index + 1 :]]
            self.solver.add(self.z3.AtMost(*same_round, capacity - 1))

    def witness(self, rounds):
        self.solver.set(timeout=_remaining_ms(self.deadline))
        status = self.solver.check(self.finish <= rounds)
        if status == self.z3.sat:
            return self.solver.model()
        if status == self.z3.unsat:
            return None
        reason = self.solver.reason_unknown()
        raise _ExactUnproved(
            "timeout" if reason in ("timeout", "canceled") else "solver-unknown",
            f"exact authoring stopped at {rounds} rounds ({reason}); minimum remains unproved",
        )

    def positions(self, model):
        return {
            name: model.eval(variable).as_long()
            for name, variable in self.variables.items()
        }


def _exact_positions(
    graph, order, pins, latest, resources, *, max_rounds, timeout_ms, round_limit
):
    if max_rounds is not None and (type(max_rounds) is not int or max_rounds < 0):
        raise ValueError("max_rounds must be a nonnegative integer")
    timeout = DEFAULT_EXACT_TIMEOUT_MS if timeout_ms is None else timeout_ms
    if type(timeout) is not int or not 1 <= timeout <= _MAX_TIMEOUT_MS:
        raise ValueError(f"timeout_ms must be an integer from 1 to {_MAX_TIMEOUT_MS}")
    deadline = monotonic_ns() + timeout * 1_000_000
    if not graph:
        return 0, {}

    earliest = _earliest(graph, order, pins)
    users = defaultdict(list)
    for name, used in resources.items():
        for resource in used:
            users[resource].append(name)
    lower = max(earliest.values()) + 1
    for resource, names in users.items():
        lower = max(lower, (len(names) + resource.capacity - 1) // resource.capacity)

    # After the final pin, any feasible witness can drop empty rounds.
    # Moving the remaining rounds earlier preserves every upper deadline.
    upper = min(
        round_limit, max(pins.values(), default=-1) + 1 + len(graph) - len(pins)
    )
    limit = upper if max_rounds is None else min(max_rounds, upper)
    if lower > limit:
        raise ValueError(
            f"no authored schedule fits within {limit} rounds; dependencies, fixed rounds and capacity require at least {lower}"
        )
    _charge_model(graph, users)
    encoding = _Encoding(graph, earliest, latest, users, deadline)
    result = _search(encoding, lower, limit)
    if result is None:
        raise ValueError(
            f"no authored schedule fits within {limit} rounds (unsatisfiable)"
        )
    rounds, model = result
    return rounds, encoding.positions(model)
