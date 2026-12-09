import unittest
from collections import Counter
from dataclasses import replace

from test_runtime_xml import _replay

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
    replay_plan,
    validate,
)
from commscheduler.composition import compose_plans
from commscheduler.io import plan_document, read_plan


class CompositionTests(unittest.TestCase):
    def test_reduce_scatter_and_allgather_infer_a_pipelined_allreduce(self):
        topology = Topology.preset("complete", 2)
        scatter = compile_plan(topology, Request("reduce-scatter", 2))
        gather = compile_plan(topology, Request("allgather", 2))
        plan = compose_plans((scatter, gather))
        self.assertEqual(plan.request, Request("allreduce", 4))
        self.assertEqual(
            (len(scatter.rounds), len(gather.rounds), len(plan.rounds)), (3, 2, 4)
        )
        self.assertTrue(
            any(
                any(isinstance(operation, Reduce) for operation in row)
                and any(isinstance(operation, Transfer) for operation in row)
                for row in plan.rounds
            )
        )
        inputs = [[4, 6, 9, 11], [12, 21, 33, 45]]
        self.assertEqual(replay_plan(plan, inputs).values, ((16, 27, 42, 56),) * 2)
        self.assertEqual(
            replay_plan(plan, inputs).values,
            replay_plan(gather, replay_plan(scatter, inputs).values).values,
        )
        self.assertEqual(plan, read_plan(plan_document(plan)))

    def test_shared_constraints_and_original_provenance_survive_xml_replay(self):
        ring = Topology.preset("ring", 3)
        topology = Topology(
            3,
            ring.links,
            (
                CapacityGroup(
                    "fabric",
                    1,
                    tuple((link.source, link.target) for link in ring.links),
                ),
            ),
        )
        stages = tuple(
            compile_plan(topology, Request(kind, 2))
            for kind in ("reduce-scatter", "allgather")
        )
        plan = compose_plans(stages, request=Request("allreduce", 6))
        inputs = [[37 * rank + index for index in range(6)] for rank in range(3)]
        outputs, contributors = _replay(export_commscheduler_xml(plan, channels=2), inputs)
        expected = (tuple(map(sum, zip(*inputs))),) * 3
        self.assertEqual(outputs, expected)
        self.assertEqual(replay_plan(plan, inputs).values, expected)
        self.assertEqual(
            contributors,
            (
                tuple(
                    Counter(Slot(rank, index) for rank in range(3))
                    for index in range(6)
                ),
            )
            * 3,
        )
        self.assertEqual(validate(plan).capacity_group_peaks, (("fabric", 1),))
        self.assertIs(plan.topology, topology)

    def test_three_stages_infer_exact_custom_copy_and_sum_contract(self):
        topology = Topology.preset("line", 2)
        exchange = compile_plan(topology, Request("alltoall", 1))
        local_mix = CustomRequest(
            (2, 2),
            (((Slot(0, 0), Slot(1, 0)),), ((Slot(0, 1), Slot(1, 1)),)),
        )
        mixing = compile_plan(topology, local_mix)
        gather = compile_plan(topology, Request("allgather", 1))
        sources = ((Slot(0, 0), Slot(0, 1)), (Slot(1, 0), Slot(1, 1)))
        plan = compose_plans(iter((exchange, mixing, gather)))
        self.assertEqual(plan.request, CustomRequest((2, 2), (sources, sources)))
        inputs = [[4, 7], [10, 20]]
        self.assertEqual(replay_plan(plan, inputs).values, ((11, 30),) * 2)
        self.assertEqual(
            replay_plan(plan, inputs).values,
            replay_plan(
                gather, replay_plan(mixing, replay_plan(exchange, inputs).values).values
            ).values,
        )

    def test_diagnostic_rejects_aliases_that_double_count_one_original_slot(self):
        topology = Topology(1, ())
        duplicate = CustomRequest((1,), (((Slot(0, 0),), (Slot(0, 0),)),))
        combine = CustomRequest((2,), (((Slot(0, 0), Slot(0, 1)),),))
        stages = tuple(compile_plan(topology, spec) for spec in (duplicate, combine))
        self.assertEqual(
            replay_plan(stages[1], replay_plan(stages[0], [[3]]).values).values, ((6,),)
        )
        with self.assertRaisesRegex(
            ValueError,
            "stage 2 reduction at rank 0 would count original input 0:0 twice",
        ):
            compose_plans(stages)

    def test_rejects_duplicates_created_by_ingathering_the_same_contributor(self):
        topology = Topology.preset("line", 2)
        stages = tuple(
            compile_plan(topology, Request(kind, 1))
            for kind in ("allgather", "reduce-scatter")
        )
        with self.assertRaisesRegex(ValueError, "would count original input .* twice"):
            compose_plans(stages)

    def test_repeated_copy_outputs_remain_legal(self):
        topology = Topology.preset("line", 2)
        first = CustomRequest((1, 0), (((Slot(0, 0),), (Slot(0, 0),)), ()))
        second = CustomRequest((2, 0), ((), ((Slot(0, 0),), (Slot(0, 1),))))
        composed = compose_plans(
            tuple(compile_plan(topology, spec) for spec in (first, second))
        )
        self.assertEqual(
            composed.request,
            CustomRequest((1, 0), ((), ((Slot(0, 0),), (Slot(0, 0),)))),
        )
        self.assertEqual(replay_plan(composed, [[13], []]).values, ((), (13, 13)))

    def test_checks_topology_extents_and_stage_validity_before_composing(self):
        topology = Topology.preset("line", 2)
        scatter = compile_plan(topology, Request("reduce-scatter", 1))
        gather = compile_plan(topology, Request("allgather", 1))
        with self.assertRaisesRegex(ValueError, "at least two verified Plan stages"):
            compose_plans((scatter,))
        with self.assertRaisesRegex(ValueError, "at least two verified Plan stages"):
            compose_plans((scatter, None))
        with self.assertRaisesRegex(ValueError, "stage 2 topology differs"):
            compose_plans(
                (
                    scatter,
                    compile_plan(
                        Topology(2, (Link(0, 1, 2), Link(1, 0, 2))), gather.request
                    ),
                )
            )
        with self.assertRaisesRegex(
            ValueError, "stage 2 input counts .* do not match stage 1 output counts"
        ):
            compose_plans((scatter, compile_plan(topology, Request("allgather", 3))))
        bad = replace(gather, outputs=((0, 0), gather.outputs[1]))
        with self.assertRaisesRegex(
            ValueError, "stage 2 is invalid: .* incorrect collective provenance"
        ):
            compose_plans((scatter, bad))

    def test_explicit_result_request_is_verified_even_for_matching_dimensions(self):
        topology = Topology.preset("line", 2)
        stages = tuple(
            compile_plan(topology, Request(kind, 1))
            for kind in ("reduce-scatter", "allgather")
        )
        with self.assertRaisesRegex(ValueError, "result request must be"):
            compose_plans(stages, request="allreduce")
        with self.assertRaisesRegex(
            ValueError, "result request input counts do not match stage 1"
        ):
            compose_plans(stages, request=Request("allreduce", 1))
        with self.assertRaisesRegex(
            ValueError, "output counts do not match the final stage"
        ):
            compose_plans(stages, request=Request("reduce-scatter", 1))
        with self.assertRaisesRegex(ValueError, "incorrect collective provenance"):
            compose_plans(stages, request=Request("alltoall", 1))

    def test_budgets_bound_preflight_and_origin_merging(self):
        topology = Topology(1, ())
        first = CustomRequest((1 << 40,), (((Slot(0, 0),),),))
        enormous = Plan(topology, first, (), ((0,),))
        local = compile_plan(topology, Request("allreduce", 1))
        with self.assertRaisesRegex(
            ValueError, "composition exceeds its work item budget"
        ):
            compose_plans((enormous, local))

        topology = Topology.preset("line", 2)
        scatter = compile_plan(topology, Request("reduce-scatter", 1))
        gather = compile_plan(topology, Request("allgather", 1))
        self.assertEqual(
            replay_plan(
                compose_plans((scatter, gather), max_work_items=50), [[1, 2], [3, 4]]
            ).values,
            ((4, 6),) * 2,
        )
        with self.assertRaisesRegex(
            ValueError, "composition exceeds its work item budget"
        ):
            compose_plans((scatter, gather), max_work_items=29)
        with self.assertRaisesRegex(ValueError, "work item budget must be an integer"):
            compose_plans((scatter, gather), max_work_items=False)
