import json
import unittest
from dataclasses import replace
from pathlib import Path

from commscheduler import (
    CapacityGroup,
    CustomRequest,
    Link,
    Request,
    Slot,
    Topology,
    Transfer,
    compile_plan,
    export_commscheduler_xml,
    read_commscheduler_xml,
    replay_plan,
    replay_runtime_program,
    validate,
)
from commscheduler.io import plan_document, read_plan, read_topology
from commscheduler.isomorphism import relabel_topology
from commscheduler.replan import ReplanFailure, replan_collective

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _fixture(name):
    return read_topology(
        json.loads((_EXAMPLES / f"replan-{name}-topology.json").read_text())
    )


def _edges(plan):
    return [
        (op.source.rank, op.target.rank)
        for row in plan.rounds
        for op in row
        if isinstance(op, Transfer)
    ]


class ReplanTests(unittest.TestCase):
    def test_sustained_capacity_reduction_then_removal_retains_two_feasible_phases(
        self,
    ):
        source = _fixture("base")
        failed = _fixture("failed")
        narrowed = replace(
            source,
            links=tuple(
                replace(link, capacity=1)
                if (link.source, link.target) == (2, 3)
                else link
                for link in source.links
            ),
        )
        request = Request("broadcast", 4, 0)
        prior = compile_plan(source, request)
        limited = replan_collective(prior, narrowed)
        repaired = replan_collective(limited.plan, failed)
        fresh = compile_plan(failed, request)

        self.assertEqual(limited.mode, "repaired")
        self.assertEqual(limited.preserved_rounds, 2)
        self.assertEqual(limited.plan.rounds[:2], prior.rounds[:2])
        self.assertEqual(limited.first_conflict.reason, "link-capacity")
        self.assertEqual(
            (limited.first_conflict.used, limited.first_conflict.limit), (2, 1)
        )
        self.assertEqual(limited.extra_transfers, 0)

        self.assertEqual(repaired.mode, "repaired")
        self.assertEqual(repaired.preserved_rounds, 2)
        self.assertEqual(repaired.plan.rounds[:2], prior.rounds[:2])
        self.assertEqual(repaired.first_conflict.reason, "missing-link")
        self.assertEqual(repaired.first_conflict.edge, (2, 3))
        self.assertEqual(
            (repaired.rerouted_transfers, repaired.extra_transfers), (4, 4)
        )
        self.assertEqual(repaired.plan.outputs, prior.outputs)
        self.assertNotIn((2, 3), _edges(repaired.plan))
        self.assertEqual(_edges(repaired.plan).count((2, 1)), 4)
        self.assertEqual(
            (validate(repaired.plan).transfers, validate(fresh).transfers), (16, 12)
        )
        self.assertEqual(repaired.plan, read_plan(plan_document(repaired.plan)))
        inputs = [[4, 11, 29, 37], [], [], []]
        self.assertEqual(
            replay_plan(repaired.plan, inputs).values, ((4, 11, 29, 37),) * 4
        )
        self.assertEqual(
            replay_plan(limited.plan, inputs).values, replay_plan(fresh, inputs).values
        )

    def test_inferred_fresh_plan_is_not_needed_for_stock_xml_with_shared_limits(self):
        source = Topology.preset("complete", 3, capacity=2)
        links = tuple(
            link for link in source.links if (link.source, link.target) != (0, 2)
        )
        target = Topology(
            3,
            links,
            (
                CapacityGroup(
                    "fabric", 2, tuple((link.source, link.target) for link in links)
                ),
            ),
        )
        request = Request("alltoall", 2)
        original = compile_plan(source, request)
        repaired = replan_collective(original, target).plan
        self.assertEqual(request, repaired.request)
        self.assertEqual(validate(repaired).capacity_group_peaks, (("fabric", 2),))
        self.assertNotIn((0, 2), _edges(repaired))
        inputs = [[33 * rank + index for index in range(6)] for rank in range(3)]
        before = replay_runtime_program(
            read_commscheduler_xml(export_commscheduler_xml(original)), inputs
        )
        after = replay_runtime_program(
            read_commscheduler_xml(export_commscheduler_xml(repaired)), inputs
        )
        self.assertEqual(after, before)
        self.assertEqual(
            after.values, replay_plan(compile_plan(target, request), inputs).values
        )

    def test_shared_pool_conflict_has_a_witness_and_does_not_change_routes(self):
        source = Topology.preset("line", 2)
        shared = replace(
            source, capacity_groups=(CapacityGroup("bus", 1, ((0, 1), (1, 0))),)
        )
        original = compile_plan(source, Request("allgather", 1))
        repaired = replan_collective(original, shared)
        conflict = repaired.first_conflict
        self.assertEqual(
            (conflict.reason, conflict.group, conflict.used, conflict.limit),
            ("shared-capacity", "bus", 2, 1),
        )
        self.assertEqual(
            (conflict.round_index, conflict.operation_index, conflict.edge),
            (0, 1, (1, 0)),
        )
        self.assertEqual(repaired.extra_transfers, 0)
        self.assertEqual(len(repaired.plan.rounds), 2)
        self.assertCountEqual(_edges(original), _edges(repaired.plan))

    def test_same_rank_plan_remains_unchanged_when_only_costs_or_names_change(self):
        source = Topology(
            2, (Link(0, 1), Link(1, 0)), (CapacityGroup("old", 2, ((0, 1), (1, 0))),)
        )
        target = Topology(
            2,
            (Link(0, 1, cost=9), Link(1, 0)),
            (CapacityGroup("new", 2, ((0, 1), (1, 0))),),
        )
        plan = compile_plan(source, Request("allreduce", 2))
        result = replan_collective(plan, target)
        self.assertEqual(result.mode, "unchanged")
        self.assertEqual(result.preserved_rounds, len(plan.rounds))
        self.assertEqual(result.rank_mapping, (0, 1))
        self.assertEqual(result.plan.rounds, plan.rounds)
        self.assertEqual(result.plan.outputs, plan.outputs)
        self.assertIs(result.plan.topology, target)
        self.assertIsNone(result.first_conflict)

    def test_exact_rank_relabel_is_opt_in_with_a_bounded_identity_fallback(self):
        source = Topology(3, (Link(0, 1, 2, 1), Link(1, 2, 3, 2), Link(2, 0, 4, 3)))
        mapping = (2, 1, 0)
        target = relabel_topology(source, mapping)
        plan = compile_plan(source, Request("broadcast", 1, 0))
        remapped = replan_collective(plan, target, allow_relabel=True)
        self.assertEqual(remapped.mode, "relabeled")
        self.assertEqual(remapped.preserved_rounds, len(plan.rounds))
        self.assertEqual(remapped.rank_mapping, mapping)
        self.assertEqual(remapped.plan.request.root, 2)
        self.assertEqual(replay_plan(remapped.plan, [[], [], [7]]).values, ((7,),) * 3)

        fallback = replan_collective(
            plan, target, allow_relabel=True, max_isomorphism_states=1
        )
        self.assertEqual(fallback.mode, "repaired")
        self.assertEqual(fallback.rank_mapping, (0, 1, 2))
        self.assertEqual(fallback.plan.request.root, 0)
        self.assertEqual(replay_plan(fallback.plan, [[7], [], []]).values, ((7,),) * 3)

    def test_required_output_and_original_relay_failures_are_distinct(self):
        source = _fixture("base")
        request = Request("broadcast", 1, 0)
        original = compile_plan(source, request)
        unreachable = replace(
            source, links=tuple(link for link in source.links if link.target != 3)
        )
        with self.assertRaisesRegex(
            ReplanFailure, "input rank 0 cannot reach required output rank 3"
        ) as error:
            replan_collective(original, unreachable)
        self.assertEqual(
            (error.exception.reason, error.exception.edge),
            ("output-unreachable", (0, 3)),
        )

        custom_request = CustomRequest((1, 0, 0, 0), ((), (), (), ((Slot(0, 0),),)))
        custom_source = Topology(4, (Link(0, 1), Link(1, 2), Link(2, 3)))
        custom_target = Topology(4, (Link(0, 3), Link(1, 2), Link(2, 3)))
        original = compile_plan(custom_source, custom_request)
        fresh = compile_plan(custom_target, custom_request)
        self.assertEqual(
            replay_plan(fresh, [[19], [], [], []]).values, ((), (), (), (19,))
        )
        with self.assertRaisesRegex(
            ReplanFailure, "original handoff 0->1 has no directed route"
        ) as error:
            replan_collective(original, custom_target)
        self.assertEqual(
            (error.exception.reason, error.exception.edge),
            ("transfer-unreachable", (0, 1)),
        )
        self.assertEqual(error.exception.round_index, 0)

    def test_new_path_prefers_fewer_hops_and_retains_an_unreachable_unused_rank(self):
        source = Topology(5, (Link(0, 4),))
        request = CustomRequest((1, 0, 0, 0, 0), ((), (), (), (), ((Slot(0, 0),),)))
        plan = compile_plan(source, request)
        target = Topology(
            5,
            (
                Link(0, 1, cost=2),
                Link(1, 4, cost=1),
                Link(1, 2, cost=1),
                Link(2, 4, cost=1),
                Link(0, 2, cost=1),
            ),
        )
        repaired = replan_collective(plan, target)
        self.assertEqual(_edges(repaired.plan), [(0, 2), (2, 4)])
        self.assertEqual(
            replay_plan(repaired.plan, [[43], [], [], [], []]).values,
            ((), (), (), (), (43,)),
        )

        target = Topology(
            5,
            (
                Link(0, 1, cost=1),
                Link(1, 2, cost=1),
                Link(2, 4, cost=1),
                Link(0, 3, cost=9),
                Link(3, 4, cost=9),
            ),
        )
        self.assertEqual(_edges(replan_collective(plan, target).plan), [(0, 3), (3, 4)])

    def test_budget_and_original_plan_validity_are_checked(self):
        source, target = _fixture("base"), _fixture("failed")
        original = compile_plan(source, Request("broadcast", 4, 0))
        with self.assertRaisesRegex(
            ReplanFailure, "more than 3 extra transfers"
        ) as error:
            replan_collective(original, target, max_extra_transfers=3)
        self.assertEqual(error.exception.reason, "extra-transfer-budget")
        with self.assertRaisesRegex(ReplanFailure, "within 4 rounds") as error:
            replan_collective(original, target, max_rounds=4)
        self.assertEqual(error.exception.reason, "round-budget")
        with self.assertRaisesRegex(ValueError, "requires the same rank count"):
            replan_collective(original, Topology.preset("line", 3))
        with self.assertRaisesRegex(ValueError, "requires a Plan"):
            replan_collective(None, target)
        with self.assertRaisesRegex(ValueError, "allow_relabel must be a Boolean"):
            replan_collective(original, target, allow_relabel=1)
        with self.assertRaisesRegex(ValueError, "extra transfer budget"):
            replan_collective(original, target, max_extra_transfers=-1)
        wrong = replace(
            original,
            outputs=(tuple(reversed(original.outputs[0])), *original.outputs[1:]),
        )
        with self.assertRaisesRegex(ValueError, "incorrect collective provenance"):
            replan_collective(wrong, target)
