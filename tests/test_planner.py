from dataclasses import replace
import json
import unittest

from msccl import Link, Plan, Reduce, Request, Slot, Topology, Transfer, compile_plan, simulate, validate
from msccl.io import export_csv, export_dot, plan_document, read_plan, read_topology, topology_document


class PlannerTests(unittest.TestCase):
    def test_collective_results_on_every_preset(self):
        alltoall = [[rank * 100 + index for index in range(6)] for rank in range(3)]
        cases = [
            ("allgather", None, [[1, 2], [3, 4], [5, 6]], ((1, 2, 3, 4, 5, 6),) * 3),
            ("allreduce", None, [[1, 2], [3, 4], [5, 6]], ((9, 12),) * 3),
            ("broadcast", 1, [[], [11, 12], []], ((11, 12),) * 3),
            ("alltoall", None, alltoall, ((0, 1, 100, 101, 200, 201), (2, 3, 102, 103, 202, 203),
                                        (4, 5, 104, 105, 204, 205))),
            ("reduce-scatter", None, alltoall, ((300, 303), (306, 309), (312, 315))),
        ]
        for shape in ("ring", "line", "complete"):
            for name, root, inputs, outputs in cases:
                with self.subTest(shape=shape, collective=name):
                    plan = compile_plan(Topology.preset(shape, 3), Request(name, 2, root))
                    self.assertEqual(simulate(plan, inputs), outputs)
                    stats = validate(plan)
                    self.assertEqual(stats.peak_link_load, 1)
                    self.assertGreater(stats.transfers, 0)
                    self.assertEqual(stats.reductions > 0, name in ("allreduce", "reduce-scatter"))

    def test_single_rank_collectives_lower_to_no_operations(self):
        for name in ("allgather", "allreduce", "broadcast", "alltoall", "reduce-scatter"):
            with self.subTest(collective=name):
                request = Request(name, 2, 0 if name == "broadcast" else None)
                plan = compile_plan(Topology.preset("ring", 1), request)
                self.assertEqual(plan.rounds, ())
                self.assertEqual(simulate(plan, [[3, -7]]), ((3, -7),))

    def test_higher_cost_direct_route_yields_to_weighted_two_hop_route(self):
        topology = Topology(3, (Link(0, 2, cost=9), Link(1, 2, cost=1), Link(0, 1, cost=1)))
        plan = compile_plan(topology, Request("broadcast", 1, 0))
        transfers = [(op.source.rank, op.target.rank) for row in plan.rounds for op in row]
        self.assertEqual(transfers, [(0, 1), (1, 2)])
        self.assertEqual(simulate(plan, [[9], [], []]), ((9,),) * 3)
        with self.assertRaisesRegex(ValueError, "cannot receive contributions"):
            compile_plan(topology, Request("allreduce", 1))

    def test_capacity_reduces_rounds_on_an_independent_link(self):
        request = Request("broadcast", 7, 0)
        small = validate(compile_plan(Topology(2, (Link(0, 1),)), request))
        wide = validate(compile_plan(Topology(2, (Link(0, 1, capacity=3),)), request))
        self.assertEqual((small.rounds, wide.rounds), (7, 3))
        self.assertEqual((small.peak_link_load, wide.peak_link_load), (1, 3))

    def test_json_roundtrip_is_independent_of_link_input_order(self):
        topology = Topology.preset("complete", 4, capacity=2)
        shuffled = Topology(topology.ranks, tuple(reversed(topology.links)))
        self.assertEqual(topology, read_topology(topology_document(shuffled)))
        request = Request("allreduce", 5)
        first = compile_plan(topology, request)
        second = compile_plan(shuffled, request)
        self.assertEqual(first, second)
        doc = json.loads(json.dumps(plan_document(first)))
        self.assertEqual(first, read_plan(doc))

    def test_exports_report_actual_link_traffic(self):
        topology = Topology(3, (Link(0, 1), Link(1, 2), Link(0, 2, cost=8)))
        plan = compile_plan(topology, Request("broadcast", 1, 0))
        self.assertEqual(export_csv(plan).splitlines(), [
            "round,kind,sources,target_rank,target_slot",
            "0,transfer,0:0,1,0", "1,transfer,1:0,2,0",
        ])
        self.assertIn('r0 -> r2 [label="0 transfers / capacity 1"];', export_dot(plan))


class VerifierTests(unittest.TestCase):
    def test_reads_do_not_see_same_round_writes(self):
        topology = Topology.preset("line", 3)
        request = Request("broadcast", 1, 0)
        plan = Plan(
            topology, request,
            rounds=((Transfer(Slot(0, 0), Slot(1, 0)), Transfer(Slot(1, 0), Slot(2, 0))),),
            outputs=((0,), (0,), (0,)),
        )
        with self.assertRaisesRegex(ValueError, "round 0 reads unavailable rank 1 slot 0"):
            validate(plan)

    def test_capacity_and_directed_link_are_checked_independently(self):
        topology = Topology(2, (Link(0, 1),))
        plan = Plan(
            topology, Request("broadcast", 2, 0),
            rounds=((Transfer(Slot(0, 0), Slot(1, 0)), Transfer(Slot(0, 1), Slot(1, 1))),),
            outputs=((0, 1), (0, 1)),
        )
        with self.assertRaisesRegex(ValueError, "exceeds capacity"):
            validate(plan)
        with self.assertRaisesRegex(ValueError, "missing link"):
            validate(replace(plan, topology=Topology(2, (Link(1, 0),))))

    def test_bad_provenance_is_rejected_even_for_equal_numeric_inputs(self):
        topology = Topology.preset("line", 2)
        plan = compile_plan(topology, Request("allgather", 1))
        bad = replace(plan, outputs=(tuple(reversed(plan.outputs[0])), plan.outputs[1]))
        with self.assertRaisesRegex(ValueError, "incorrect collective provenance"):
            simulate(bad, [[5], [5]])

    def test_duplicate_contribution_is_rejected_after_structurally_valid_sum(self):
        topology = Topology.preset("line", 2)
        plan = Plan(
            topology, Request("allreduce", 1),
            ((Transfer(Slot(0, 0), Slot(1, 1)),),
             (Transfer(Slot(1, 1), Slot(0, 1)),),
             (Reduce((Slot(0, 0), Slot(0, 1)), Slot(0, 2)),)), ((2,), (1,)),
        )
        with self.assertRaisesRegex(ValueError, "incorrect collective provenance"):
            validate(plan)

    def test_rejects_reused_storage_and_unavailable_output_slots(self):
        topology = Topology.preset("line", 2)
        plan = compile_plan(topology, Request("allgather", 1))
        with self.assertRaisesRegex(ValueError, "overwrites"):
            validate(replace(plan, rounds=((Transfer(Slot(0, 0), Slot(1, 0)),),)))
        with self.assertRaisesRegex(ValueError, "unavailable slot"):
            validate(replace(plan, outputs=((0, 999), plan.outputs[1])))

    def test_validates_shape_links_format_and_finite_inputs(self):
        with self.assertRaisesRegex(ValueError, "duplicate link"):
            Topology(2, (Link(0, 1), Link(0, 1)))
        with self.assertRaisesRegex(ValueError, "outside the topology"):
            compile_plan(Topology.preset("line", 2), Request("broadcast", 1, 2))
        plan = compile_plan(Topology.preset("line", 2), Request("allreduce", 1))
        with self.assertRaisesRegex(ValueError, "finite number"):
            simulate(plan, [[float("inf")], [1]])
        with self.assertRaisesRegex(ValueError, "format"):
            read_plan({**plan_document(plan), "format": "old"})
        with self.assertRaisesRegex(ValueError, "outside the topology"):
            Topology(2, (Link(0, 2),))
        with self.assertRaisesRegex(ValueError, "positive|at least|greater than"):
            Request("allgather", True)
