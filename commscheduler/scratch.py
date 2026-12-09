# Licensed under the MIT License.

"""Allocate contiguous scratch ranges under a fixed happens-before graph."""

from collections import deque
from dataclasses import dataclass
from itertools import combinations

from .exact import _MAX_MODEL_TERMS, _budget_ms, _ExactUnproved, _search

_MAX_CHAIN_PAIRS = 400_000


class ScratchAllocationError(ValueError):
    """An exact scratch bound is infeasible or could not be proved."""

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class _Lifetime:
    start: int
    size: int
    accesses: int
    before: int

    def interferes(self, other):
        return bool(self.accesses & ~other.before and other.accesses & ~self.before)


def _greedy_offsets(lifetimes):
    allocated, offsets = [], []
    extent = 0
    for region in lifetimes:
        for index, (offset, capacity, last_accesses) in enumerate(allocated):
            if region.size <= capacity and not last_accesses & ~region.before:
                allocated[index] = (offset, capacity, region.accesses)
                break
        else:
            offset = extent
            allocated.append((offset, region.size, region.accesses))
            extent += region.size
        offsets.append(offset)
    return tuple(offsets), extent


def _interference_graph(lifetimes, deadline):
    # Prefer wide ranges when finding a set of pairwise interfering lifetimes.
    ranked = sorted(range(len(lifetimes)), key=lambda i: -lifetimes[i].size)
    adjacency = [0] * len(ranked)
    pairs = []
    for left, right in combinations(range(len(ranked)), 2):
        if lifetimes[ranked[left]].interferes(lifetimes[ranked[right]]):
            adjacency[left] |= 1 << right
            adjacency[right] |= 1 << left
            pairs.append((ranked[left], ranked[right]))
    lower = 0
    for seed, neighbors in enumerate(adjacency):
        _budget_ms(deadline)
        width = lifetimes[ranked[seed]].size
        while neighbors:
            member = (neighbors & -neighbors).bit_length() - 1
            width += lifetimes[ranked[member]].size
            neighbors &= adjacency[member]
        lower = max(lower, width)
    return pairs, lower


def _match_lifetimes(ordered, deadline):
    """Find a maximum matching over the left and right copies of the poset."""
    successors, predecessors = [None] * len(ordered), [None] * len(ordered)
    for root in range(len(ordered)):
        reached = {}
        queue = deque((root,))
        while queue:
            _budget_ms(deadline)
            left = queue.popleft()
            for right in ordered[left]:
                if right in reached:
                    continue
                reached[right] = left
                matched = predecessors[right]
                if matched is not None:
                    queue.append(matched)
                    continue
                # Reverse the matching along this alternating path.
                while right is not None:
                    left = reached[right]
                    displaced = successors[left]
                    successors[left], predecessors[right] = right, left
                    right = displaced
                queue.clear()
                break
    return successors, predecessors


def _matching_antichain(ordered, successors, predecessors, deadline):
    # In a maximum matching, reachable left copies and unreachable right
    # copies give the complement of a minimum vertex cover.
    left_reached = {index for index, match in enumerate(successors) if match is None}
    right_reached = set()
    queue = deque(sorted(left_reached))
    while queue:
        _budget_ms(deadline)
        left = queue.popleft()
        for right in ordered[left]:
            if right == successors[left] or right in right_reached:
                continue
            right_reached.add(right)
            matched = predecessors[right]
            if matched is None:
                raise RuntimeError("scratch lifetime matching has an augmenting path")
            if matched not in left_reached:
                left_reached.add(matched)
                queue.append(matched)
    return left_reached - right_reached


def _uniform_offsets(lifetimes, width, deadline):
    ordered = []
    for index, item in enumerate(lifetimes):
        _budget_ms(deadline)
        ordered.append(
            tuple(
                right
                for right in range(index + 1, len(lifetimes))
                if not item.accesses & ~lifetimes[right].before
            )
        )
    successors, predecessors = _match_lifetimes(ordered, deadline)
    antichain = _matching_antichain(ordered, successors, predecessors, deadline)
    heads = [index for index, previous in enumerate(predecessors) if previous is None]
    if len(antichain) != len(heads) or any(
        not lifetimes[left].interferes(lifetimes[right])
        for left, right in combinations(antichain, 2)
    ):
        raise RuntimeError("scratch chain count lacks a matching antichain certificate")

    offsets = [-1] * len(lifetimes)
    for chain, slot in enumerate(heads):
        while slot is not None:
            offsets[slot] = chain * width
            slot = successors[slot]
    return tuple(offsets), len(heads) * width


class _ScratchEncoding:
    def __init__(self, lifetimes, pairs, upper, greedy, deadline):
        try:
            import z3
        except ImportError as error:
            raise ScratchAllocationError(
                "dependency",
                "exact scratch allocation requires z3-solver; install commscheduler-planner[exact]",
            ) from error

        self.z3 = z3
        self.context = z3.Context()
        self.solver = z3.Solver(ctx=self.context)
        self.solver.set(random_seed=0, threads=1)
        self.deadline = deadline
        self.greedy, self.greedy_extent = greedy
        self.offsets = tuple(
            z3.Int(f"offset_{index}", ctx=self.context)
            for index in range(len(lifetimes))
        )
        self.extent = z3.Int("extent", ctx=self.context)
        ends = tuple(
            offset + item.size
            for offset, item in zip(self.offsets, lifetimes, strict=True)
        )
        self.solver.add(self.extent <= upper, *(offset >= 0 for offset in self.offsets))
        self.solver.add(*(end <= self.extent for end in ends))
        # Translations of every feasible placement include one touching slot 0.
        self.solver.add(z3.Or(*(offset == 0 for offset in self.offsets)))
        for index, (left, right) in enumerate(pairs):
            if index % 256 == 0:
                _budget_ms(self.deadline)
            self.solver.add(
                z3.Or(
                    ends[left] <= self.offsets[right], ends[right] <= self.offsets[left]
                )
            )

    def witness(self, extent):
        timeout_ms = _budget_ms(self.deadline)
        if extent == self.greedy_extent:
            return self.greedy
        self.solver.set(timeout=timeout_ms)
        self.solver.push()
        self.solver.add(self.extent <= extent)
        result = self.solver.check()
        if result == self.z3.unknown:
            detail = self.solver.reason_unknown()
            reason = (
                "timeout" if detail in {"timeout", "canceled"} else "solver-unknown"
            )
            raise _ExactUnproved(reason, detail)
        _budget_ms(self.deadline)
        offsets = None
        if result == self.z3.sat:
            model = self.solver.model()
            offsets = tuple(model.eval(offset).as_long() for offset in self.offsets)
        self.solver.pop()
        return offsets


def _verify_placement(lifetimes, offsets, extent):
    if len(lifetimes) != len(offsets) or any(
        not 0 <= offset <= extent - item.size
        for offset, item in zip(offsets, lifetimes, strict=True)
    ):
        raise RuntimeError("exact scratch solver returned an out-of-bounds placement")
    for (left, a), (right, b) in combinations(zip(offsets, lifetimes, strict=True), 2):
        if left < right + b.size and right < left + a.size and a.interferes(b):
            raise RuntimeError("exact scratch solver overlapped interfering lifetimes")


def _exact_offsets(lifetimes, cap, deadline):
    """Return a minimum extent, or raise when a bounded proof is unavailable."""
    if not lifetimes:
        return (), 0
    try:
        _budget_ms(deadline)
        result = _solve_offsets(lifetimes, cap, deadline)
        _budget_ms(deadline)
        return result
    except _ExactUnproved as error:
        detail = (
            "exact scratch allocation timed out before establishing a minimum"
            if error.reason == "timeout"
            else f"exact scratch solver returned {error} before establishing a minimum"
        )
        raise ScratchAllocationError(error.reason, detail) from error


def _solve_offsets(lifetimes, cap, deadline):
    lower = max(item.size for item in lifetimes)
    if cap is not None and lower > cap:
        raise ScratchAllocationError(
            "infeasible",
            f"scratch budget of {cap} is below the proven bound of {lower}",
        )
    size = len(lifetimes)
    uniform = all(item.size == lower for item in lifetimes)
    pairs = size * (size - 1) // 2
    terms = pairs if uniform else pairs + 3 * size
    limit = _MAX_CHAIN_PAIRS if uniform else _MAX_MODEL_TERMS
    if terms > limit:
        raise ScratchAllocationError(
            "model-limit", "exact scratch allocation exceeds the model size limit"
        )

    greedy = _greedy_offsets(lifetimes)
    if greedy[1] == lower:
        return greedy
    if uniform:
        offsets, extent = _uniform_offsets(lifetimes, lower, deadline)
        if cap is not None and extent > cap:
            raise ScratchAllocationError(
                "infeasible",
                f"scratch budget of {cap} is below the proven bound of {extent}",
            )
        _verify_placement(lifetimes, offsets, extent)
        return offsets, extent
    upper = greedy[1] if cap is None else min(greedy[1], cap)
    pairs, lower = _interference_graph(lifetimes, deadline)
    if lower > upper:
        raise ScratchAllocationError(
            "infeasible",
            f"scratch budget of {upper} is below the proven bound of {lower}",
        )
    if greedy[1] == lower:
        return greedy
    encoding = _ScratchEncoding(lifetimes, pairs, upper, greedy, deadline)
    result = _search(encoding, lower, upper)
    if result is None:
        raise ScratchAllocationError(
            "infeasible",
            f"no scratch placement fits within {upper} slots (unsatisfiable)",
        )
    extent, offsets = result
    _verify_placement(lifetimes, offsets, extent)
    return offsets, extent
