import unittest
from itertools import chain

from test_runtime_xml import _replay

from commscheduler import (
    CapacityGroup,
    CustomRequest,
    Link,
    Plan,
    Request,
    Slot,
    Topology,
    Transfer,
    compile_plan,
    export_commscheduler_xml,
    replay_plan,
    validate,
)
from commscheduler.io import plan_document, read_plan
from commscheduler.replication import expand_plan_instances


def _layout_rows(rows, width, interleaved):
    result = []
    for start in range(0, len(rows[0]), width):
        slices = [row[start : start + width] for row in rows]
        result.extend(chain.from_iterable(zip(*slices) if interleaved else slices))
    return tuple(result)


def _reference(collective, inputs, width, root):
    ranks = len(inputs)
    if collective == "broadcast":
        return (tuple(inputs[root]),) * ranks
    if collective == "allgather":
        return (tuple(chain.from_iterable(inputs)),) * ranks
    if collective == "alltoall":
        return tuple(
            tuple(
                chain.from_iterable(
                    row[rank * width : (rank + 1) * width] for row in inputs
                )
            )
            for rank in range(ranks)
        )
    sums = tuple(map(sum, zip(*inputs)))
    if collective == "allreduce":
        return (sums,) * ranks
    return tuple(sums[rank * width : (rank + 1) * width] for rank in range(ranks))


class ReplicationTests(unittest.TestCase):
    def test_all_builtin_collectives_with_both_layouts_and_shared_capacity(self):
        ring = Topology.preset("ring", 3, capacity=2)
        ring_edges = tuple((link.source, link.target) for link in ring.links)
        topology = Topology(
            3, ring.links, (CapacityGroup("shared-ring", 1, ring_edges),)
        )
        width = 2
        count = 3
        for kind in (
            "allgather",
            "allreduce",
            "alltoall",
            "broadcast",
            "reduce-scatter",
        ):
            root = 1 if kind == "broadcast" else None
            request = Request(kind, width, root)
            base = compile_plan(topology, request)
            inputs = [
                [
                    [
                        1000 * instance + 100 * rank + index
                        for index in range(request.input_count(3, rank))
                    ]
                    for rank in range(3)
                ]
                for instance in range(count)
            ]
            expected = [_reference(kind, trial, width, root) for trial in inputs]
            for layout in ("blocked", "interleaved"):
                with self.subTest(collective=kind, layout=layout):
                    interleaved = layout == "interleaved"
                    plan = expand_plan_instances(base, count, layout=layout)
                    physical_input = [
                        _layout_rows(rows, width, interleaved) for rows in zip(*inputs)
                    ]
                    physical_output = tuple(
                        _layout_rows(rows, width, interleaved)
                        for rows in zip(*expected)
                    )
                    self.assertIs(plan.topology, topology)
                    self.assertEqual(plan.request, Request(kind, width * count, root))
                    self.assertEqual(
                        replay_plan(plan, physical_input).values, physical_output
                    )
                    stats = validate(plan)
                    self.assertEqual(stats.capacity_group_peaks, (("shared-ring", 1),))
                    self.assertEqual(stats.transfers, validate(base).transfers * count)
                    self.assertEqual(read_plan(plan_document(plan)), plan)

    def test_layouts_replicate_the_base_chunk_routes_at_different_input_offsets(self):
        base = compile_plan(Topology.preset("line", 2), Request("allreduce", 2))
        expected = {"blocked": {1, 3}, "interleaved": {2, 3}}
        for layout, indices in expected.items():
            plan = expand_plan_instances(base, 2, layout=layout)
            forwarded_inputs = {
                op.source.index
                for row in plan.rounds
                for op in row
                if isinstance(op, Transfer)
                and op.source.rank == 0
                and op.source.index < 4
            }
            self.assertEqual(forwarded_inputs, indices)

    def test_expanded_schedules_round_trip_through_runtime_xml(self):
        topology = Topology.preset("line", 2)
        for kind in ("allgather", "allreduce", "alltoall", "reduce-scatter"):
            base = compile_plan(topology, Request(kind, 2))
            for layout in ("blocked", "interleaved"):
                with self.subTest(collective=kind, layout=layout):
                    plan = expand_plan_instances(base, 2, layout=layout)
                    inputs = [
                        [
                            50 * rank + index
                            for index in range(plan.request.input_count(2, rank))
                        ]
                        for rank in range(2)
                    ]
                    actual, _ = _replay(export_commscheduler_xml(plan, channels=2), inputs)
                    self.assertEqual(actual, _reference(kind, inputs, 4, None))
                    self.assertEqual(actual, replay_plan(plan, inputs).values)

    def test_custom_request_layout_respects_variable_rank_extents(self):
        base_request = CustomRequest(
            (2, 3),
            (((Slot(0, 0), Slot(1, 2)), (Slot(1, 0),)), ((Slot(0, 1),),)),
        )
        base = compile_plan(Topology.preset("line", 2), base_request)
        first = ((3, 7), (2, 4, 9))
        second = ((30, 70), (20, 40, 90))
        for layout, result in (
            ("blocked", ((12, 2, 120, 20), (7, 70))),
            ("interleaved", ((12, 120, 2, 20), (7, 70))),
        ):
            with self.subTest(layout=layout):
                plan = expand_plan_instances(base, 2, layout=layout)
                self.assertEqual(plan.request.input_counts, (4, 6))
                self.assertEqual(tuple(map(len, plan.outputs)), (4, 2))
                inputs = [
                    _layout_rows(rows, len(rows[0]), layout == "interleaved")
                    for rows in zip(first, second)
                ]
                self.assertEqual(replay_plan(plan, inputs).values, result)

    def test_repacking_removes_unused_round_barriers_and_respects_shared_budget(self):
        topology = Topology(
            3,
            (Link(0, 1), Link(0, 2)),
            (CapacityGroup("egress", 1, ((0, 1), (0, 2))),),
        )
        base = compile_plan(topology, Request("broadcast", 1, 0))
        with_gap = Plan(topology, base.request, ((), (), *base.rounds), base.outputs)
        self.assertEqual(
            expand_plan_instances(base, 3), expand_plan_instances(with_gap, 3)
        )
        expanded = expand_plan_instances(with_gap, 3)
        self.assertEqual(validate(expanded).rounds, 6)
        self.assertEqual(
            replay_plan(expanded, [[7, 8, 9], [], []]).values, ((7, 8, 9),) * 3
        )

    def test_single_instance_retains_verified_base_and_local_outputs(self):
        base = compile_plan(Topology(1, ()), Request("allreduce", 2))
        for layout in ("blocked", "interleaved"):
            self.assertIs(expand_plan_instances(base, 1, layout=layout), base)
            expanded = expand_plan_instances(base, 2, layout=layout)
            self.assertEqual(expanded.rounds, ())
            self.assertEqual(
                replay_plan(expanded, [[1, 3, 5, 7]]).values, ((1, 3, 5, 7),)
            )

    def test_rejects_invalid_base_plan_layout_and_work_budget(self):
        base = compile_plan(Topology.preset("line", 2), Request("allgather", 1))
        invalid = Plan(
            base.topology, base.request, base.rounds, ((0, 0), base.outputs[1])
        )
        with self.assertRaisesRegex(ValueError, "incorrect collective provenance"):
            expand_plan_instances(invalid, 2)
        with self.assertRaisesRegex(ValueError, "requires a Plan"):
            expand_plan_instances(None, 2)
        with self.assertRaisesRegex(ValueError, "instance count must be an integer"):
            expand_plan_instances(base, True)
        with self.assertRaisesRegex(ValueError, "must be blocked or interleaved"):
            expand_plan_instances(base, 2, layout="unknown")
        with self.assertRaisesRegex(ValueError, "work item budget must be an integer"):
            expand_plan_instances(base, 2, max_work_items=0)
        with self.assertRaisesRegex(ValueError, "exceeds the budget of 10 work items"):
            expand_plan_instances(base, 3, max_work_items=10)

    def test_checks_input_output_and_scratch_bounds_before_allocating_buffers(self):
        huge_input = CustomRequest((1 << 40,), (((Slot(0, 0),),),))
        input_plan = Plan(Topology(1, ()), huge_input, (), ((0,),))
        with self.assertRaisesRegex(
            ValueError, "rank 0 expanded input extent .* exceeds 32768 chunks"
        ):
            expand_plan_instances(input_plan, 2)

        repeated = CustomRequest((1,), (((Slot(0, 0),), (Slot(0, 0),)),))
        output_plan = Plan(Topology(1, ()), repeated, (), ((0, 0),))
        with self.assertRaisesRegex(
            ValueError, "rank 0 expanded output extent 32770 exceeds 32768 chunks"
        ):
            expand_plan_instances(output_plan, 16385)

        topology = Topology(2, (Link(0, 1),))
        request = Request("broadcast", 1, 0)
        rounds = (
            (Transfer(Slot(0, 0), Slot(1, 0)),),
            (Transfer(Slot(0, 0), Slot(1, 1)),),
        )
        scratch_plan = Plan(topology, request, rounds, ((0,), (0,)))
        with self.assertRaisesRegex(
            ValueError, "rank 1 expanded scratch extent 32770 exceeds 32768 chunks"
        ):
            expand_plan_instances(scratch_plan, 16385)
