import json
import unittest
from dataclasses import replace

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
    replay_plan,
    validate,
    validate_with_capacity,
)
from commscheduler.io import (
    custom_collective_document,
    export_csv,
    export_dot,
    plan_document,
    read_custom_collective,
    read_plan,
    read_topology,
    topology_document,
)


class PlannerTests(unittest.TestCase):
    def test_collective_results_on_every_preset(self):
        alltoall = [[rank * 100 + index for index in range(6)] for rank in range(3)]
        cases = [
            ("allgather", None, [[1, 2], [3, 4], [5, 6]], ((1, 2, 3, 4, 5, 6),) * 3),
            ("allreduce", None, [[1, 2], [3, 4], [5, 6]], ((9, 12),) * 3),
            ("broadcast", 1, [[], [11, 12], []], ((11, 12),) * 3),
            (
                "alltoall",
                None,
                alltoall,
                (
                    (0, 1, 100, 101, 200, 201),
                    (2, 3, 102, 103, 202, 203),
                    (4, 5, 104, 105, 204, 205),
                ),
            ),
            ("reduce-scatter", None, alltoall, ((300, 303), (306, 309), (312, 315))),
        ]
        for shape in ("ring", "line", "complete"):
            for name, root, inputs, outputs in cases:
                with self.subTest(shape=shape, collective=name):
                    plan = compile_plan(
                        Topology.preset(shape, 3), Request(name, 2, root)
                    )
                    self.assertEqual(replay_plan(plan, inputs).values, outputs)
                    stats = validate(plan)
                    self.assertEqual(stats.peak_link_load, 1)
                    self.assertGreater(stats.transfers, 0)
                    self.assertEqual(
                        stats.reductions > 0, name in ("allreduce", "reduce-scatter")
                    )

    def test_single_rank_collectives_lower_to_no_operations(self):
        for name in (
            "allgather",
            "allreduce",
            "broadcast",
            "alltoall",
            "reduce-scatter",
        ):
            with self.subTest(collective=name):
                request = Request(name, 2, 0 if name == "broadcast" else None)
                plan = compile_plan(Topology.preset("ring", 1), request)
                self.assertEqual(plan.rounds, ())
                self.assertEqual(replay_plan(plan, [[3, -7]]).values, ((3, -7),))

    def test_higher_cost_direct_route_yields_to_weighted_two_hop_route(self):
        topology = Topology(
            3, (Link(0, 2, cost=9), Link(1, 2, cost=1), Link(0, 1, cost=1))
        )
        plan = compile_plan(topology, Request("broadcast", 1, 0))
        transfers = [
            (op.source.rank, op.target.rank) for row in plan.rounds for op in row
        ]
        self.assertEqual(transfers, [(0, 1), (1, 2)])
        self.assertEqual(replay_plan(plan, [[9], [], []]).values, ((9,),) * 3)
        with self.assertRaisesRegex(ValueError, "cannot receive contributions"):
            compile_plan(topology, Request("allreduce", 1))

    def test_route_comparison_uses_shorter_hop_route_when_it_finishes_earlier(self):
        topology = Topology(
            3,
            (
                Link(0, 1),
                Link(1, 2),
                Link(0, 2, capacity=4, cost=9),
            ),
        )
        request = Request("broadcast", 4, 0)
        direct = compile_plan(topology, request, routing="compare")
        baseline = compile_plan(topology, request)

        self.assertEqual((validate(baseline).rounds, validate(direct).rounds), (5, 4))
        self.assertEqual(
            replay_plan(direct, [[1, 2, 3, 4], [], []]).values, ((1, 2, 3, 4),) * 3
        )
        self.assertEqual({op.source.rank for row in direct.rounds for op in row}, {0})

    def test_capacity_routes_win_when_low_cost_and_shortest_hop_link_is_narrow(self):
        topology = Topology(
            3,
            (
                Link(0, 1, capacity=4, cost=2),
                Link(1, 2, capacity=4, cost=2),
                Link(0, 2, capacity=1),
            ),
        )
        request = Request("broadcast", 4, 0)
        compared = compile_plan(topology, request, routing="compare")
        self.assertEqual(
            (
                validate(compile_plan(topology, request)).rounds,
                validate(compared).rounds,
            ),
            (4, 2),
        )
        self.assertEqual(
            {(op.source.rank, op.target.rank) for op in compared.rounds[1]}, {(1, 2)}
        )

        limited = replace(
            topology, capacity_groups=(CapacityGroup("egress", 1, ((0, 1), (0, 2))),)
        )
        limited_comparison = compile_plan(limited, request, routing="compare")
        self.assertEqual(limited_comparison, compile_plan(limited, request))
        self.assertEqual(
            validate(limited_comparison).capacity_group_peaks, (("egress", 1),)
        )

    def test_tied_route_comparison_preserves_the_cost_plan(self):
        topology = Topology.preset("line", 3)
        request = Request("allreduce", 5)
        self.assertEqual(
            compile_plan(topology, request, routing="compare"),
            compile_plan(topology, request),
        )
        with self.assertRaisesRegex(ValueError, "unknown routing strategy"):
            compile_plan(topology, request, routing="unknown")

    def test_capacity_reduces_rounds_on_an_independent_link(self):
        request = Request("broadcast", 7, 0)
        small = validate(compile_plan(Topology(2, (Link(0, 1),)), request))
        wide = validate(compile_plan(Topology(2, (Link(0, 1, capacity=3),)), request))
        self.assertEqual((small.rounds, wide.rounds), (7, 3))
        self.assertEqual((small.peak_link_load, wide.peak_link_load), (1, 3))

    def test_shared_capacity_delays_otherwise_parallel_transfers(self):
        topology = Topology(3, (Link(0, 1, capacity=2), Link(0, 2, capacity=2)))
        request = Request("broadcast", 3, 0)
        direct = compile_plan(topology, request)
        limited = replace(
            topology, capacity_groups=(CapacityGroup("nic", 2, ((0, 1), (0, 2))),)
        )
        scheduled = compile_plan(limited, request)

        self.assertEqual((validate(direct).rounds, validate(scheduled).rounds), (2, 3))
        self.assertEqual(validate(scheduled).capacity_group_peaks, (("nic", 2),))
        self.assertEqual(
            replay_plan(scheduled, [[5, 7, 9], [], []]).values, ((5, 7, 9),) * 3
        )
        with self.assertRaisesRegex(
            ValueError, "round 0 exceeds shared capacity of group 'nic'"
        ):
            validate(replace(direct, topology=limited))

    def test_shared_capacity_with_overlapping_group_memberships(self):
        topology = Topology(
            4,
            tuple(Link(0, rank, capacity=2) for rank in range(1, 4)),
            (
                CapacityGroup("egress", 2, ((0, 1), (0, 2), (0, 3))),
                CapacityGroup("bridge", 1, ((0, 2), (0, 3))),
            ),
        )
        plan = compile_plan(topology, Request("broadcast", 1, 0))
        self.assertEqual(
            [[op.target.rank for op in row] for row in plan.rounds], [[1, 2], [3]]
        )
        self.assertEqual(
            validate(plan).capacity_group_peaks, (("bridge", 1), ("egress", 2))
        )
        _, detail = validate_with_capacity(plan)
        self.assertEqual(detail["groups"]["bridge"]["saturated_rounds"], 2)
        self.assertEqual(detail["groups"]["egress"]["saturated_rounds"], 1)
        self.assertEqual(plan, read_plan(json.loads(json.dumps(plan_document(plan)))))
        reversed_groups = tuple(
            replace(group, links=tuple(reversed(group.links)))
            for group in reversed(topology.capacity_groups)
        )
        reordered = replace(
            topology,
            links=tuple(reversed(topology.links)),
            capacity_groups=reversed_groups,
        )
        self.assertEqual(plan, compile_plan(reordered, plan.request))

    def test_shared_capacity_across_different_sources_and_unused_group(self):
        topology = Topology(
            3,
            (Link(0, 1), Link(1, 2), Link(2, 1)),
            (
                CapacityGroup("fabric", 1, ((0, 1), (1, 2))),
                CapacityGroup("return", 1, ((2, 1),)),
            ),
        )
        plan = compile_plan(topology, Request("broadcast", 2, 0))
        self.assertEqual(validate(plan).rounds, 4)
        self.assertEqual(
            validate(plan).capacity_group_peaks, (("fabric", 1), ("return", 0))
        )
        self.assertEqual(replay_plan(plan, [[1, 2], [], []]).values, ((1, 2),) * 3)

        stats, usage = validate_with_capacity(plan)
        self.assertEqual(stats, validate(plan))
        self.assertEqual(usage["groups"]["fabric"]["saturated_rounds"], 4)
        self.assertEqual(usage["groups"]["fabric"]["first_peak_round"], 0)
        self.assertEqual(usage["groups"]["return"]["transfers"], 0)
        self.assertIsNone(usage["groups"]["return"]["first_peak_round"])
        self.assertEqual([link["transfers"] for link in usage["links"]], [2, 2, 0])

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
        self.assertEqual(
            export_csv(plan).splitlines(),
            [
                "round,kind,sources,target_rank,target_slot",
                "0,transfer,0:0,1,0",
                "1,transfer,1:0,2,0",
            ],
        )
        self.assertIn('r0 -> r2 [label="0 transfers / capacity 1"];', export_dot(plan))


class CustomCollectiveTests(unittest.TestCase):
    def test_partial_topology_supports_fanout_sum_and_local_output(self):
        topology = Topology(5, (Link(0, 1), Link(1, 2), Link(1, 3)))
        spec = CustomRequest(
            (2, 1, 0, 0, 1),
            (
                (),
                (),
                ((Slot(1, 0), Slot(0, 0)), (Slot(0, 1),)),
                ((Slot(0, 0),),),
                ((Slot(4, 0),),),
            ),
        )
        plan = compile_plan(topology, spec, routing="compare")
        self.assertEqual(
            replay_plan(plan, [[4, 8], [6], [], [], [3]]).values,
            ((), (), (10, 8), (4,), (3,)),
        )
        # The first input reaches rank 1 once, even though two destinations use it.
        stats = validate(plan)
        self.assertEqual((stats.transfers, stats.reductions), (6, 1))
        self.assertEqual(plan, read_plan(json.loads(json.dumps(plan_document(plan)))))
        self.assertEqual(spec, read_custom_collective(custom_collective_document(spec)))
        self.assertEqual(spec.output_sources[2][0], (Slot(0, 0), Slot(1, 0)))

    def test_reports_unreachable_requested_output(self):
        topology = Topology(3, (Link(0, 1),))
        spec = CustomRequest((1, 0, 0), ((), (), ((Slot(0, 0),),)))
        with self.assertRaisesRegex(ValueError, "rank 0 cannot reach rank 2"):
            compile_plan(topology, spec)

    def test_spec_rejects_invalid_counts_sources_and_topology_mismatch(self):
        with self.assertRaisesRegex(ValueError, "one or more input slots"):
            CustomRequest((1,), (((),),))
        with self.assertRaisesRegex(ValueError, "at least one output"):
            CustomRequest((1,), ((),))
        with self.assertRaisesRegex(ValueError, "input count and an output row"):
            CustomRequest((2,), ((), ()))
        with self.assertRaisesRegex(ValueError, "input count must be an integer"):
            CustomRequest((True,), (((Slot(0, 0),),),))
        with self.assertRaisesRegex(ValueError, "nonexistent input 1:0"):
            CustomRequest((1,), (((Slot(1, 0),),),))
        with self.assertRaisesRegex(ValueError, "nonexistent input 0:1"):
            CustomRequest((1,), (((Slot(0, 1),),),))
        with self.assertRaisesRegex(ValueError, "repeats an input slot"):
            CustomRequest((1,), (((Slot(0, 0), Slot(0, 0)),),))
        with self.assertRaisesRegex(ValueError, "must be an array"):
            read_custom_collective(
                {
                    "format": "commscheduler.collective/v2",
                    "input_counts": [1],
                    "output_sources": [{}],
                }
            )

        spec = CustomRequest((1,), (((Slot(0, 0),),),))
        with self.assertRaisesRegex(
            ValueError, "rank count 1 does not match topology rank count 2"
        ):
            compile_plan(Topology.preset("line", 2), spec)

    def test_verifier_rejects_same_numeric_output_with_wrong_origin(self):
        topology = Topology(2, (Link(0, 1),))
        spec = CustomRequest((2, 0), ((), ((Slot(0, 0),), (Slot(0, 1),))))
        plan = compile_plan(topology, spec)
        with self.assertRaisesRegex(
            ValueError, "rank 1 output 0 has incorrect collective provenance"
        ):
            replay_plan(
                replace(plan, outputs=((), tuple(reversed(plan.outputs[1])))),
                [[5, 5], []],
            ).values
        with self.assertRaisesRegex(ValueError, "output slots do not match"):
            replace(plan, outputs=((), ()))


class VerifierTests(unittest.TestCase):
    def test_reads_do_not_see_same_round_writes(self):
        topology = Topology.preset("line", 3)
        request = Request("broadcast", 1, 0)
        plan = Plan(
            topology,
            request,
            rounds=(
                (Transfer(Slot(0, 0), Slot(1, 0)), Transfer(Slot(1, 0), Slot(2, 0))),
            ),
            outputs=((0,), (0,), (0,)),
        )
        with self.assertRaisesRegex(
            ValueError, "round 0 reads unavailable rank 1 slot 0"
        ):
            validate(plan)

    def test_capacity_and_directed_link_are_checked_independently(self):
        topology = Topology(2, (Link(0, 1),))
        plan = Plan(
            topology,
            Request("broadcast", 2, 0),
            rounds=(
                (Transfer(Slot(0, 0), Slot(1, 0)), Transfer(Slot(0, 1), Slot(1, 1))),
            ),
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
            replay_plan(bad, [[5], [5]]).values

    def test_duplicate_contribution_is_rejected_after_structurally_valid_sum(self):
        topology = Topology.preset("line", 2)
        plan = Plan(
            topology,
            Request("allreduce", 1),
            (
                (Transfer(Slot(0, 0), Slot(1, 1)),),
                (Transfer(Slot(1, 1), Slot(0, 1)),),
                (Reduce((Slot(0, 0), Slot(0, 1)), Slot(0, 2)),),
            ),
            ((2,), (1,)),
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
            replay_plan(plan, [[float("inf")], [1]]).values
        with self.assertRaisesRegex(ValueError, "format"):
            read_plan({**plan_document(plan), "format": "old"})
        with self.assertRaisesRegex(ValueError, "outside the topology"):
            Topology(2, (Link(0, 2),))
        with self.assertRaisesRegex(ValueError, "positive|at least|greater than"):
            Request("allgather", True)

    def test_capacity_group_rejects_invalid_resources(self):
        topology = Topology.preset("line", 2)
        group = CapacityGroup("pipe", 1, ((0, 1),))
        with self.assertRaisesRegex(ValueError, "duplicate capacity group"):
            replace(topology, capacity_groups=(group, group))
        with self.assertRaisesRegex(ValueError, "references missing link 1->2"):
            replace(topology, capacity_groups=(CapacityGroup("pipe", 1, ((1, 2),)),))
        with self.assertRaisesRegex(ValueError, "duplicate link"):
            replace(group, links=((0, 1), (0, 1)))
        with self.assertRaisesRegex(ValueError, "include at least one link"):
            replace(group, links=())
        with self.assertRaisesRegex(ValueError, "capacity group limit"):
            replace(group, capacity=True)
        with self.assertRaisesRegex(ValueError, "name must be nonempty"):
            replace(group, name=" ")
        document = topology_document(topology)
        self.assertNotIn("capacity_groups", document)
        with self.assertRaisesRegex(ValueError, "must be an array"):
            read_topology({**document, "capacity_groups": {}})
