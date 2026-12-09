import unittest
from dataclasses import replace
from importlib.util import find_spec
from unittest.mock import patch

from commscheduler import (
    CapacityGroup,
    CustomRequest,
    Link,
    Request,
    Slot,
    Topology,
    compile_plan,
    replay_plan,
    validate,
)
from commscheduler.io import plan_document, read_plan

DIAMOND = Topology(4, (Link(0, 1), Link(0, 2), Link(1, 3), Link(2, 3)))
BROADCAST = Request("broadcast", 2, 0)


class ExactRoutingValidationTests(unittest.TestCase):
    def test_local_outputs_need_no_solver_or_rounds(self):
        with patch.dict("sys.modules", {"z3": None}):
            for name in ("allgather", "allreduce", "reduce-scatter"):
                with self.subTest(collective=name):
                    plan = compile_plan(
                        Topology(1, ()), Request(name, 2), routing="exact", max_rounds=0
                    )
                    self.assertEqual(plan.rounds, ())
                    self.assertEqual(replay_plan(plan, [[8, 3]]).values, ((8, 3),))

    def test_invalid_options_report_specific_errors(self):
        with self.assertRaisesRegex(ValueError, "require exact routing"):
            compile_plan(DIAMOND, BROADCAST, max_rounds=2)
        with self.assertRaisesRegex(
            ValueError, "max_rounds must be a nonnegative integer"
        ):
            compile_plan(DIAMOND, BROADCAST, routing="exact", max_rounds=True)
        with self.assertRaisesRegex(ValueError, "timeout_ms must be an integer"):
            compile_plan(DIAMOND, BROADCAST, routing="exact", timeout_ms=0)

    def test_large_contribution_spaces_are_rejected_before_solving(self):
        topology = Topology.preset("complete", 20)
        with self.assertRaisesRegex(
            ValueError, "model exceeds its size limit for one round"
        ):
            compile_plan(topology, Request("allreduce", 1), routing="exact")

    def test_reachability_and_horizon_lower_bound_before_solver(self):
        with self.assertRaisesRegex(
            ValueError, r"rank 0 cannot reach requested output ranks \[2, 3\]"
        ):
            compile_plan(Topology(4, (Link(0, 1),)), BROADCAST, routing="exact")
        with self.assertRaisesRegex(ValueError, "directed paths require at least 2"):
            compile_plan(DIAMOND, BROADCAST, routing="exact", max_rounds=1)

    def test_missing_solver_blocks_a_nonlocal_request(self):
        with (
            patch.dict("sys.modules", {"z3": None}),
            self.assertRaisesRegex(ValueError, "requires z3-solver"),
        ):
            compile_plan(DIAMOND, BROADCAST, routing="exact")


@unittest.skipUnless(find_spec("z3"), "z3-solver is an optional dependency")
class ExactCopyTests(unittest.TestCase):
    def test_diamond_sends_chunks_on_different_paths(self):
        heuristic = compile_plan(DIAMOND, BROADCAST, routing="compare")
        exact = compile_plan(DIAMOND, BROADCAST, routing="exact", max_rounds=2)

        self.assertEqual((validate(heuristic).rounds, validate(exact).rounds), (3, 2))
        self.assertEqual(validate(exact).transfers, 6)
        self.assertEqual(replay_plan(exact, [[4, 9], [], [], []]).values, ((4, 9),) * 4)
        self.assertEqual(exact, read_plan(plan_document(exact)))

    def test_shared_group_adds_a_provably_necessary_round(self):
        group = CapacityGroup("downlink", 1, ((1, 3), (2, 3)))
        topology = replace(DIAMOND, capacity_groups=(group,))
        with self.assertRaisesRegex(
            ValueError, r"no plan fits within 2 rounds \(unsatisfiable\)"
        ):
            compile_plan(topology, BROADCAST, routing="exact", max_rounds=2)

        plan = compile_plan(topology, BROADCAST, routing="exact")
        self.assertEqual(
            (validate(plan).rounds, validate(plan).capacity_group_peaks),
            (3, (("downlink", 1),)),
        )
        self.assertEqual(replay_plan(plan, [[9, 4], [], [], []]).values, ((9, 4),) * 4)

    def test_each_overlapping_capacity_group_constrains_its_members(self):
        topology = Topology(
            4,
            (Link(0, 1), Link(0, 2), Link(0, 3)),
            (
                CapacityGroup("first", 1, ((0, 1), (0, 2))),
                CapacityGroup("second", 1, ((0, 2), (0, 3))),
            ),
        )
        with self.assertRaisesRegex(ValueError, "unsatisfiable"):
            compile_plan(topology, BROADCAST, routing="exact", max_rounds=3)

        plan = compile_plan(topology, BROADCAST, routing="exact")
        self.assertEqual(validate(plan).rounds, 4)
        self.assertEqual(
            validate(plan).capacity_group_peaks, (("first", 1), ("second", 1))
        )

    def test_first_satisfiable_search_horizon_is_refined(self):
        topology = Topology(3, (Link(0, 1), Link(0, 2, capacity=3)))
        plan = compile_plan(topology, Request("broadcast", 3, 0), routing="exact")
        self.assertEqual(validate(plan).rounds, 3)
        self.assertEqual(
            replay_plan(plan, [[1, 5, 9], [], []]).values, ((1, 5, 9),) * 3
        )

    def test_gather_and_exchange_preserve_distinct_input_layouts(self):
        ring = Topology.preset("ring", 3)
        gather = compile_plan(ring, Request("allgather", 1), routing="exact")
        self.assertEqual(validate(gather).rounds, 2)
        self.assertEqual(replay_plan(gather, [[1], [2], [3]]).values, ((1, 2, 3),) * 3)

        exchange = compile_plan(ring, Request("alltoall", 1), routing="exact")
        self.assertEqual(validate(exchange).rounds, 3)
        self.assertEqual(
            replay_plan(exchange, [[0, 1, 2], [3, 4, 5], [6, 7, 8]]).values,
            ((0, 3, 6), (1, 4, 7), (2, 5, 8)),
        )

    def test_custom_outputs_can_reuse_copies_and_ignore_disconnected_ranks(self):
        topology = Topology(5, (Link(0, 1), Link(1, 2), Link(1, 3)))
        left, right, local = Slot(0, 0), Slot(0, 1), Slot(4, 0)
        spec = CustomRequest(
            (2, 0, 0, 0, 1),
            ((), (), ((right,), (right,)), ((right,), (left,)), ((local,),)),
        )
        plan = compile_plan(topology, spec, routing="exact")

        self.assertEqual((validate(plan).rounds, validate(plan).transfers), (3, 5))
        self.assertEqual(
            replay_plan(plan, [[7, 8], [], [], [], [9]]).values,
            ((), (), (8, 8), (8, 7), (9,)),
        )
        self.assertEqual(plan.outputs[2][0], plan.outputs[2][1])

    def test_model_limit_never_claims_infeasibility_past_the_searched_bound(self):
        topology = replace(
            DIAMOND, capacity_groups=(CapacityGroup("port", 1, ((1, 3), (2, 3))),)
        )
        with (
            patch("commscheduler.exact._MAX_MODEL_TERMS", 40),
            self.assertRaisesRegex(
                ValueError,
                "no plan within 2 rounds; exact model size limit prevents further search",
            ),
        ):
            compile_plan(topology, BROADCAST, routing="exact")

    def test_solver_unknown_does_not_return_a_claimed_optimum(self):
        import z3

        with (
            patch.object(z3.Solver, "check", return_value=z3.unknown),
            patch.object(
                z3.Solver,
                "reason_unknown",
                return_value="timeout",
            ),
            self.assertRaisesRegex(ValueError, "minimum remains unproved"),
        ):
            compile_plan(DIAMOND, BROADCAST, routing="exact")
