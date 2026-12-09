import unittest
from collections import Counter
from heapq import heappop, heappush
from importlib.util import find_spec
from itertools import combinations, count
from unittest.mock import patch

from commscheduler import (
    CapacityGroup,
    CustomRequest,
    Link,
    Plan,
    Reduce,
    Request,
    Slot,
    Topology,
    Transfer,
    compile_plan,
    export_commscheduler_xml,
    read_commscheduler_xml,
    replan_collective,
    replay_plan,
    replay_runtime_program,
    validate,
)
from commscheduler.exact import _ExactUnproved
from commscheduler.replan import ReplanFailure


def _allreduce_failure():
    source = Topology.preset("complete", 3)
    target = Topology(3, (Link(0, 1), Link(0, 2), Link(1, 0), Link(2, 1)))
    plan = Plan(
        source,
        Request("allreduce", 1),
        (
            (Transfer(Slot(0, 0), Slot(1, 1)),),
            (Reduce((Slot(1, 1), Slot(1, 0)), Slot(1, 2)),),
            (Transfer(Slot(1, 2), Slot(2, 1)),),
            (Reduce((Slot(2, 1), Slot(2, 0)), Slot(2, 2)),),
            (
                Transfer(Slot(2, 2), Slot(0, 1)),
                Transfer(Slot(2, 2), Slot(1, 3)),
            ),
        ),
        ((1,), (3,), (2,)),
    )
    return plan, target


def _expressions(plan):
    """Replay the Plan to ordered tuples, independent of the scheduler."""
    values = {
        (rank, index): (rank, index)
        for rank in range(plan.topology.ranks)
        for index in range(plan.request.input_count(plan.topology.ranks, rank))
    }
    snapshot = [values.copy()]
    for row in plan.rounds:
        updates = {}
        for operation in row:
            target = operation.target.rank, operation.target.index
            if isinstance(operation, Transfer):
                updates[target] = values[operation.source.rank, operation.source.index]
            else:
                updates[target] = (
                    "sum",
                    *(values[slot.rank, slot.index] for slot in operation.sources),
                )
        values.update(updates)
        snapshot.append(values.copy())
    return (
        tuple(
            tuple(values[rank, index] for index in row)
            for rank, row in enumerate(plan.outputs)
        ),
        snapshot,
    )


def _exhaustive_ordered(topology, initial, goals, recipes):
    """Enumerate finite states ordered by the two independently counted costs."""
    ids = count()
    initial = frozenset(initial)
    heap = [(0, 0, next(ids), initial)]
    best = {initial: (0, 0)}
    while heap:
        transfers, rounds, _, state = heappop(heap)
        if best[state] != (transfers, rounds):
            continue
        if goals <= state:
            return transfers, rounds
        sends = [
            ((link.source, link.target), (link.target, value))
            for link in topology.links
            for rank, value in state
            if rank == link.source and (link.target, value) not in state
        ]
        reductions = [
            (None, (rank, value))
            for rank in range(topology.ranks)
            for value, children in recipes.items()
            if (rank, value) not in state
            and all((rank, child) in state for child in children)
        ]
        actions = sends + reductions
        for size in range(1, len({result for _, result in actions}) + 1):
            for step in combinations(actions, size):
                produced = {result for _, result in step}
                if len(produced) != size:
                    continue
                use = Counter(edge for edge, _ in step if edge is not None)
                if any(
                    use[link.source, link.target] > link.capacity
                    for link in topology.links
                ) or any(
                    sum(use[edge] for edge in group.links) > group.capacity
                    for group in topology.capacity_groups
                ):
                    continue
                following = state | produced
                score = transfers + sum(use.values()), rounds + 1
                if following not in best or score < best[following]:
                    best[following] = score
                    heappush(heap, (*score, next(ids), following))
    return None


def _allreduce_oracle(plan, target):
    layout, snapshots = _expressions(plan)
    a, b, c = (0, 0), (1, 0), (2, 0)
    ab = ("sum", a, b)
    abc = ("sum", ab, c)
    initial = {(rank, value) for (rank, _), value in snapshots[2].items()}
    goals = {(rank, value) for rank, row in enumerate(layout) for value in row}
    return _exhaustive_ordered(target, initial, goals, {ab: (a, b), abc: (ab, c)})


@unittest.skipUnless(find_spec("z3"), "z3-solver is an optional dependency")
class OrderedReductionReplanTests(unittest.TestCase):
    def test_allreduce_keeps_live_partial_and_proves_savings(self):
        prior, target = _allreduce_failure()
        heuristic = replan_collective(prior, target)
        optimized = replan_collective(
            prior, target, exact_suffix=True, max_extra_transfers=0
        )
        fresh = compile_plan(target, prior.request)
        self.assertEqual(optimized.preserved_rounds, 2)
        self.assertEqual(optimized.plan.rounds[:2], prior.rounds[:2])
        proof = optimized.optimality
        self.assertEqual(proof.used_prefix_slots, (Slot(1, 2),))
        self.assertEqual(
            (proof.suffix_transfers, proof.suffix_rounds),
            _allreduce_oracle(prior, target),
        )
        self.assertEqual(
            [
                (stats.transfers, stats.rounds)
                for stats in map(validate, (heuristic.plan, optimized.plan, fresh))
            ],
            [(6, 7), (4, 6), (4, 5)],
        )
        self.assertEqual(_expressions(optimized.plan)[0], _expressions(prior)[0])
        for inputs in ([[1e20], [-1e20], [1.0]], [[3], [13], [23]]):
            with self.subTest(inputs=inputs):
                self.assertEqual(
                    replay_plan(prior, inputs).values,
                    replay_plan(optimized.plan, inputs).values,
                )
                reference, actual = (
                    replay_runtime_program(
                        read_commscheduler_xml(export_commscheduler_xml(plan)), inputs
                    )
                    for plan in (prior, optimized.plan)
                )
                self.assertEqual(actual, reference)
                self.assertEqual(actual.values, replay_plan(prior, inputs).values)

    def test_overlapping_groups_and_under_budget_match_exhaustive(self):
        prior, target = _allreduce_failure()
        target = Topology(
            3,
            target.links,
            (
                CapacityGroup("near-rank-one", 1, ((0, 1), (2, 1))),
                CapacityGroup("shared-fabric", 1, ((2, 1), (1, 0))),
            ),
        )
        repaired = replan_collective(prior, target, exact_suffix=True)
        self.assertEqual(
            (repaired.optimality.suffix_transfers, repaired.optimality.suffix_rounds),
            _allreduce_oracle(prior, target),
        )
        self.assertEqual(
            validate(repaired.plan).capacity_group_peaks,
            (("near-rank-one", 1), ("shared-fabric", 1)),
        )
        with self.assertRaises(ReplanFailure) as error:
            replan_collective(prior, target, exact_suffix=True, max_rounds=5)
        self.assertEqual(error.exception.reason, "exact-suffix-budget")

    def test_equal_origin_sets_keep_distinct_grouping_and_nary_operand_order(self):
        source = Topology.preset("complete", 3)
        target = Topology(3, (Link(0, 1), Link(2, 0), Link(2, 1), Link(1, 2)))
        origins = Slot(0, 0), Slot(1, 0), Slot(2, 0)
        request = CustomRequest((1, 1, 1), ((origins,), (origins,), ()))
        prior = Plan(
            source,
            request,
            (
                (
                    Transfer(Slot(0, 0), Slot(1, 1)),
                    Transfer(Slot(2, 0), Slot(0, 1)),
                    Transfer(Slot(2, 0), Slot(1, 2)),
                ),
                (Reduce((Slot(0, 0), Slot(0, 1)), Slot(0, 2)),),
                (Transfer(Slot(1, 0), Slot(0, 3)),),
                (
                    Reduce((Slot(0, 2), Slot(0, 3)), Slot(0, 4)),
                    Reduce((Slot(1, 1), Slot(1, 0), Slot(1, 2)), Slot(1, 3)),
                ),
            ),
            ((4,), (3,), ()),
        )
        optimized = replan_collective(prior, target, exact_suffix=True)
        self.assertEqual(optimized.plan.rounds[:2], prior.rounds[:2])
        self.assertEqual(_expressions(optimized.plan)[0], _expressions(prior)[0])
        inputs = [[1e20], [-1e20], [1.0]]
        expected = ((0.0,), (1.0,), ())
        self.assertEqual(replay_plan(optimized.plan, inputs).values, expected)
        result = replay_runtime_program(
            read_commscheduler_xml(export_commscheduler_xml(optimized.plan)), inputs, request=request
        )
        self.assertEqual(result.values, expected)

    def test_local_reduction_completes_after_dropping_dead_transfer(self):
        source = Topology(2, (Link(0, 1),))
        request = CustomRequest((2, 0), (((Slot(0, 0), Slot(0, 1)),), ()))
        prior = Plan(
            source,
            request,
            (
                (
                    Transfer(Slot(0, 0), Slot(1, 0)),
                    Reduce((Slot(0, 0), Slot(0, 1)), Slot(0, 2)),
                ),
            ),
            ((2,), ()),
        )
        result = replan_collective(
            prior,
            Topology(2, ()),
            exact_suffix=True,
            max_rounds=1,
            max_extra_transfers=0,
        )
        self.assertEqual(
            (result.optimality.suffix_transfers, result.optimality.suffix_rounds),
            (0, 1),
        )
        self.assertEqual(replay_plan(result.plan, [[19, 7], []]).values, ((26,), ()))

    def test_reduce_scatter_preserves_each_distinct_destination_expression(self):
        source = Topology.preset("line", 2)
        target = Topology(
            2, source.links, (CapacityGroup("half-duplex", 1, ((0, 1), (1, 0))),)
        )
        prior = compile_plan(source, Request("reduce-scatter", 1))
        result = replan_collective(prior, target, exact_suffix=True)
        self.assertEqual(
            (result.optimality.suffix_transfers, result.optimality.suffix_rounds),
            (2, 3),
        )
        self.assertEqual(_expressions(result.plan)[0], _expressions(prior)[0])
        inputs = [[6, 17], [22, 35]]
        replay = replay_runtime_program(
            read_commscheduler_xml(export_commscheduler_xml(result.plan)), inputs
        )
        self.assertEqual(replay.values, ((28,), (52,)))
        self.assertEqual(
            replay.origins, (((Slot(0, 0), Slot(1, 0)),), ((Slot(0, 1), Slot(1, 1)),))
        )

    def test_solver_or_model_limits_never_report_a_proof(self):
        prior, target = _allreduce_failure()
        with (
            patch(
                "commscheduler.replan_ordered._OrderedEncoding.witness",
                side_effect=_ExactUnproved("solver-unknown", "unproved"),
            ),
            self.assertRaises(ReplanFailure) as error,
        ):
            replan_collective(prior, target, exact_suffix=True)
        self.assertEqual(error.exception.reason, "exact-solver-unknown")
        with (
            patch("commscheduler.replan_ordered._MAX_MODEL_TERMS", 20),
            self.assertRaises(ReplanFailure) as error,
        ):
            replan_collective(prior, target, exact_suffix=True)
        self.assertEqual(error.exception.reason, "exact-model-limit")


if __name__ == "__main__":
    unittest.main()
