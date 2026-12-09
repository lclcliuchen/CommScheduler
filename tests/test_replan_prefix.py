import unittest
from importlib.util import find_spec
from unittest.mock import patch

from commscheduler import (
    CustomRequest,
    Link,
    Slot,
    Topology,
    compile_plan,
    export_commscheduler_xml,
    read_commscheduler_xml,
    relabel_topology,
    replan_collective,
    replay_plan,
    verify_runtime_replay,
)
from commscheduler.exact import _ExactUnproved
from commscheduler.replan import ReplanFailure


def prefix_fixture():
    request = CustomRequest((1, 0, 0, 0), ((), (), (), ((Slot(0, 0),),)))
    source = Topology(4, (Link(0, 1), Link(1, 2), Link(2, 3)))
    target = Topology(4, (Link(0, 1), Link(1, 2), Link(0, 3)))
    return compile_plan(source, request), target


class ReplanPrefixTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("z3"), "exact prefix fitting requires z3-solver")
    def test_fits_the_largest_prefix_under_the_deadline(self):
        plan, target = prefix_fixture()
        result = replan_collective(
            plan,
            target,
            exact_suffix=True,
            fit_prefix=True,
            max_rounds=2,
            max_extra_transfers=0,
        )
        self.assertEqual(result.preserved_rounds, 1)
        self.assertEqual(result.prefix_fit.maximum_candidate, 2)
        self.assertEqual(result.prefix_fit.rejected, ((2, "round-budget"),))
        self.assertEqual(result.plan.rounds[:1], plan.rounds[:1])
        self.assertEqual(len(result.plan.rounds), 2)
        self.assertEqual(result.optimality.suffix_rounds, 1)

        unmodified = replan_collective(
            plan, plan.topology, exact_suffix=True, fit_prefix=True, max_rounds=3
        )
        self.assertEqual(unmodified.mode, "unchanged")
        self.assertEqual(unmodified.prefix_fit.maximum_candidate, 3)
        self.assertEqual(unmodified.prefix_fit.rejected, ())

    @unittest.skipUnless(find_spec("z3"), "exact prefix fitting requires z3-solver")
    def test_ordered_sum_fits_only_after_releasing_all_earlier_transfers(self):
        copies, target = prefix_fixture()
        request = CustomRequest((1, 0, 0, 1), ((), (), (), ((Slot(0, 0), Slot(3, 0)),)))
        original = compile_plan(copies.topology, request)
        fitted = replan_collective(
            original, target, fit_prefix=True, exact_suffix=True, max_rounds=2
        )
        self.assertEqual(fitted.preserved_rounds, 0)
        self.assertEqual(
            tuple(prefix for prefix, _ in fitted.prefix_fit.rejected), (2, 1)
        )
        self.assertEqual(
            (fitted.optimality.suffix_transfers, fitted.optimality.suffix_rounds),
            (1, 2),
        )
        inputs = ((11, 25), (), (), (31, -7))
        xml = read_commscheduler_xml(export_commscheduler_xml(fitted.plan))
        checked = verify_runtime_replay(
            fitted.plan, xml, inputs, elements_per_chunk=2, dtype="int32"
        ).runtime
        expected = replay_plan(original, inputs, elements_per_chunk=2, dtype="int32")
        self.assertEqual(
            (checked.values, checked.origins), (expected.values, expected.origins)
        )

    def test_timeout_does_not_certify_a_shorter_prefix(self):
        plan, target = prefix_fixture()
        with patch(
            "commscheduler.replan._optimize_copy_suffix",
            side_effect=_ExactUnproved("timeout", "deadline expired"),
        ) as optimize:
            with self.assertRaises(ReplanFailure) as failed:
                replan_collective(
                    plan, target, exact_suffix=True, fit_prefix=True, max_rounds=2
                )
        self.assertEqual(failed.exception.reason, "exact-timeout")
        self.assertEqual(optimize.call_count, 1)
        self.assertEqual(optimize.call_args.args[2], 2)

    @unittest.skipUnless(find_spec("z3"), "exact suffix repair requires z3-solver")
    def test_releasing_legal_rounds_meets_a_shorter_deadline_with_same_provenance(self):
        plan, target = prefix_fixture()
        default = replan_collective(plan, target, exact_suffix=True, max_rounds=3)
        self.assertEqual(default.preserved_rounds, 2)
        self.assertEqual(default.first_conflict.edge, (2, 3))
        self.assertEqual(len(default.plan.rounds), 3)
        data = ((19, -9), (), (), ())
        expected = replay_plan(plan, data, elements_per_chunk=2, dtype="int32")
        for keep in (0, 1, 2):
            with self.subTest(keep=keep):
                chosen = replan_collective(
                    plan,
                    target,
                    exact_suffix=True,
                    preserve_rounds=keep,
                    max_rounds=keep + 1,
                    max_extra_transfers=0,
                )
                self.assertEqual(chosen.preserved_rounds, keep)
                self.assertEqual(chosen.plan.rounds[:keep], plan.rounds[:keep])
                self.assertEqual(len(chosen.plan.rounds), keep + 1)
                self.assertEqual(chosen.optimality.suffix_transfers, 1)
                self.assertEqual(chosen.optimality.suffix_rounds, 1)
                program = read_commscheduler_xml(export_commscheduler_xml(chosen.plan))
                verified = verify_runtime_replay(
                    chosen.plan, program, data, elements_per_chunk=2, dtype="int32"
                ).runtime
                self.assertEqual(
                    (verified.values, verified.origins),
                    (expected.values, expected.origins),
                )

        with self.assertRaises(ReplanFailure) as unreachable:
            replan_collective(plan, target, exact_suffix=True, max_rounds=2)
        self.assertEqual(unreachable.exception.reason, "round-budget")

    @unittest.skipUnless(find_spec("z3"), "exact suffix repair requires z3-solver")
    def test_prefix_can_be_reconsidered_without_a_link_conflict_or_after_relabeling(
        self,
    ):
        plan, target = prefix_fixture()
        connected = Topology(4, (*target.links, Link(2, 3)))
        self.assertIsNone(replan_collective(plan, connected).first_conflict)
        accelerated = replan_collective(
            plan, connected, exact_suffix=True, preserve_rounds=0, max_rounds=1
        )
        self.assertIsNone(accelerated.first_conflict)
        self.assertEqual(accelerated.mode, "optimized")
        self.assertEqual(len(accelerated.plan.rounds), 1)

        mapping = (3, 2, 1, 0)
        mapped = relabel_topology(plan.topology, mapping)
        shifted = replan_collective(
            plan, mapped, allow_relabel=True, exact_suffix=True, preserve_rounds=1
        )
        self.assertEqual(shifted.rank_mapping, mapping)
        self.assertEqual(shifted.preserved_rounds, 1)
        self.assertEqual(shifted.plan.rounds[0][0].source, Slot(3, 0))
        self.assertEqual(shifted.optimality.suffix_transfers, 2)
        self.assertEqual(
            replay_plan(shifted.plan, ((), (), (), (19,))).values, ((19,), (), (), ())
        )

    def test_prefix_errors_identify_infeasible_placements_and_invalid_arguments(self):
        plan, target = prefix_fixture()
        with self.assertRaisesRegex(ValueError, "requires exact_suffix"):
            replan_collective(plan, target, preserve_rounds=1)
        with self.assertRaisesRegex(ValueError, "exceed the original schedule length"):
            replan_collective(plan, target, exact_suffix=True, preserve_rounds=4)
        with self.assertRaisesRegex(
            ReplanFailure, "only 2 are executable"
        ) as infeasible:
            replan_collective(plan, target, exact_suffix=True, preserve_rounds=3)
        self.assertEqual(infeasible.exception.reason, "prefix-conflict")
        self.assertEqual(infeasible.exception.edge, (2, 3))

        with self.assertRaisesRegex(ValueError, "requires exact_suffix and max_rounds"):
            replan_collective(plan, target, exact_suffix=True, fit_prefix=True)
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            replan_collective(
                plan,
                target,
                exact_suffix=True,
                fit_prefix=True,
                preserve_rounds=1,
                max_rounds=2,
            )
