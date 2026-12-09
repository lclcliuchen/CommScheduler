import unittest
from importlib.util import find_spec
from itertools import combinations, product

from commscheduler import (
    CapacityGroup,
    CustomRequest,
    Link,
    Reduce,
    Request,
    Slot,
    Topology,
    Transfer,
    compile_plan,
    replay_plan,
    validate,
)
from commscheduler.io import plan_document, read_plan


def _local_results(before, goals):
    results = set(before)
    for count in range(2, len(before) + 1):
        for pieces in combinations(before, count):
            joined = 0
            for piece in pieces:
                if joined & piece:
                    break
                joined |= piece
            else:
                if any((joined & goal) == joined for goal in goals):
                    results.add(joined)
    return results


def _reachable_next_round(topology, before, goal_masks):
    # Form every allowed sum from the start-of-round values. All local sums
    # can run concurrently and only published sums carry into the next state.
    local = [_local_results(rank, goal_masks) for rank in before]
    choices = []
    for link in topology.links:
        pending = before[link.source] - local[link.target]
        choices.append(
            tuple(
                values
                for count in range(min(link.capacity, len(pending)) + 1)
                for values in combinations(pending, count)
            )
        )
    for selected in product(*choices):
        usage = {
            (link.source, link.target): len(values)
            for link, values in zip(topology.links, selected, strict=True)
        }
        if any(
            sum(usage[edge] for edge in group.links) > group.capacity
            for group in topology.capacity_groups
        ):
            continue
        published = [rank.copy() for rank in local]
        for link, values in zip(topology.links, selected, strict=True):
            published[link.target].update(values)
        yield tuple(map(frozenset, published))


def _reference_minimum(topology, inputs, goals):
    frontier = {tuple(map(frozenset, inputs))}
    goal_masks = set().union(*goals)
    visited = frontier.copy()
    rounds = 0
    while frontier:
        if any(
            all(
                wanted.issubset(held) for wanted, held in zip(goals, state, strict=True)
            )
            for state in frontier
        ):
            return rounds
        frontier = {
            later
            for state in frontier
            for later in _reachable_next_round(topology, state, goal_masks)
        } - visited
        visited.update(frontier)
        rounds += 1
    return None


@unittest.skipUnless(find_spec("z3"), "z3-solver is an optional dependency")
class ExactReductionTests(unittest.TestCase):
    def test_allreduce_over_a_line_charges_a_round_for_local_reduction(self):
        topology = Topology.preset("line", 3)
        request = Request("allreduce", 1)
        with self.assertRaisesRegex(
            ValueError, "paths and local reductions require at least 3"
        ):
            compile_plan(topology, request, routing="exact", max_rounds=2)

        plan = compile_plan(topology, request, routing="exact", max_rounds=3)
        self.assertEqual(validate(plan).rounds, 3)
        self.assertEqual(
            validate(compile_plan(topology, request, routing="compare")).rounds, 6
        )
        self.assertEqual(replay_plan(plan, [[2], [-3], [7]]).values, ((6,), (6,), (6,)))
        self.assertEqual(plan, read_plan(plan_document(plan)))

    def test_reduce_scatter_keeps_each_owner_chunk_separate(self):
        request = Request("reduce-scatter", 2)
        inputs = [[rank * 33 + index for index in range(6)] for rank in range(3)]
        expected = tuple(
            tuple(
                sum(row[index] for row in inputs)
                for index in range(owner * 2, owner * 2 + 2)
            )
            for owner in range(3)
        )
        topology = Topology.preset("complete", 3, capacity=2)
        plan = compile_plan(topology, request, routing="exact", max_rounds=2)
        self.assertEqual(validate(plan).rounds, 2)
        self.assertEqual(replay_plan(plan, inputs).values, expected)

    def test_shared_capacity_can_rule_out_the_path_lower_bound(self):
        links = (Link(0, 1), Link(1, 0))
        topology = Topology(
            2, links, (CapacityGroup("half-duplex", 1, ((0, 1), (1, 0))),)
        )
        request = Request("allreduce", 1)
        with self.assertRaisesRegex(
            ValueError, r"no plan fits within 2 rounds \(unsatisfiable\)"
        ):
            compile_plan(topology, request, routing="exact", max_rounds=2)

        plan = compile_plan(topology, request, routing="exact")
        stats = validate(plan)
        self.assertEqual(
            (stats.rounds, stats.capacity_group_peaks), (3, (("half-duplex", 1),))
        )
        self.assertEqual(replay_plan(plan, [[11], [4]]).values, ((15,), (15,)))

    def test_custom_fan_in_uses_one_local_reduction_before_a_narrow_link(self):
        topology = Topology(2, (Link(0, 1),))
        sources = (Slot(0, 0), Slot(0, 1), Slot(0, 2))
        request = CustomRequest((3, 0), ((), (sources,)))
        plan = compile_plan(topology, request, routing="exact")
        first, second = plan.rounds
        (reduction,) = first
        (transfer,) = second
        self.assertIsInstance(reduction, Reduce)
        self.assertEqual(len(reduction.sources), 3)
        self.assertIsInstance(transfer, Transfer)
        self.assertEqual(transfer.source, reduction.target)
        self.assertEqual(validate(compile_plan(topology, request)).rounds, 4)
        self.assertEqual(replay_plan(plan, [[2, 3, 11], []]).values, ((), (16,)))

    def test_overlapping_custom_sums_preserve_contributions_and_reuse_identical_outputs(
        self,
    ):
        topology = Topology(4, (Link(0, 1), Link(1, 2), Link(1, 3)))
        sources = (Slot(0, 0), Slot(0, 1), Slot(0, 2))
        left = sources + (Slot(2, 0),)
        right = sources + (Slot(3, 0),)
        request = CustomRequest((3, 0, 1, 1), ((), (), (left, left), (right,)))
        with self.assertRaisesRegex(
            ValueError, r"no plan fits within 3 rounds \(unsatisfiable\)"
        ):
            compile_plan(topology, request, routing="exact", max_rounds=3)

        plan = compile_plan(topology, request, routing="exact")
        self.assertEqual(validate(plan).rounds, 4)
        self.assertEqual(plan.outputs[2][0], plan.outputs[2][1])
        self.assertEqual(
            replay_plan(plan, [[2, 3, 11], [], [17], [23]]).values,
            ((), (), (33, 33), (39,)),
        )

    def test_small_collectives_match_a_reference_search_across_topologies(self):
        fixtures = (
            (Request("allreduce", 1), ((1,), (4,)), ({5}, {5})),
            (Request("reduce-scatter", 1), ((1, 2), (4, 8)), ({5}, {10})),
            (
                CustomRequest((2, 1), ((), ((Slot(0, 0), Slot(0, 1), Slot(1, 0)),))),
                ((1, 2), (4,)),
                (set(), {7}),
            ),
        )
        for caps in product(range(3), repeat=2):
            links = tuple(
                Link(a, b, cap)
                for (a, b), cap in zip(((0, 1), (1, 0)), caps, strict=True)
                if cap
            )
            group = (
                CapacityGroup(
                    "shared", 1, tuple((link.source, link.target) for link in links)
                )
                if links
                else None
            )
            for groups in ((), (group,)) if group is not None else ((),):
                topology = Topology(2, links, groups)
                for request, inputs, goals in fixtures:
                    with self.subTest(capacities=caps, groups=groups, request=request):
                        expected = _reference_minimum(topology, inputs, goals)
                        if expected is None:
                            with self.assertRaisesRegex(ValueError, "cannot reach"):
                                compile_plan(topology, request, routing="exact")
                        else:
                            plan = compile_plan(topology, request, routing="exact")
                            self.assertEqual(validate(plan).rounds, expected)
                            self.assertEqual(
                                tuple(map(set, replay_plan(plan, inputs).values)), goals
                            )
