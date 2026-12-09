import json
import unittest
from dataclasses import replace
from pathlib import Path

import commscheduler
from commscheduler import (
    CapacityGroup,
    CustomRequest,
    Link,
    Plan,
    Request,
    Slot,
    Topology,
    compile_plan,
    export_commscheduler_xml,
    read_commscheduler_xml,
    replay_plan,
    replay_runtime_program,
    validate,
)
from commscheduler.collectives import stock_request
from commscheduler.padding import (
    PaddedLayout,
    pack_padded_inputs,
    pad_custom_plan,
    padded_layout_document,
    read_padded_layout,
    replay_padded_message,
    unpack_padded_outputs,
)


def _expected_origins(request, width):
    return tuple(
        tuple(
            tuple(Slot(slot.rank, slot.index * width + index) for slot in origins)
            for origins in row
            for index in range(width)
        )
        for row in request.output_sources
    )


def _logical_values(request, inputs, width):
    return tuple(
        tuple(sum(inputs[slot.rank][slot.index] for slot in origins) for origins in row)
        for row in _expected_origins(request, width)
    )


class PaddingTests(unittest.TestCase):
    def test_padded_replay_uses_the_public_execution_entry_point(self):
        self.assertIs(commscheduler.replay_padded_message, replay_padded_message)

    def test_gather_preserves_rounds_group_capacity_and_original_output_order(self):
        ranks, root = 3, 2
        edges = ((0, root), (1, root))
        topology = Topology(
            ranks,
            tuple(Link(*edge) for edge in edges),
            (CapacityGroup("ingress", 1, edges),),
        )
        original = stock_request("gather", ranks, 2, root=root)
        plan = compile_plan(topology, original)
        delayed = replace(plan, rounds=((), *plan.rounds, ()))
        padded = pad_custom_plan(delayed)
        self.assertEqual(padded.layout.buffer_chunks, 6)
        self.assertEqual(padded.layout.padded_request.input_counts, (6, 6, 6))
        self.assertEqual(tuple(map(len, padded.plan.outputs)), (6, 6, 6))
        self.assertEqual(padded.plan.rounds[0], ())
        self.assertEqual(padded.plan.rounds[-1], ())
        before, after = validate(delayed), validate(padded.plan)
        self.assertEqual(
            (before.rounds, before.transfers, before.capacity_group_peaks),
            (after.rounds, after.transfers, after.capacity_group_peaks),
        )
        self.assertEqual(
            [op.target.index for round_ in padded.plan.rounds for op in round_],
            list(range(6, 10)),
        )
        inputs = ((1, 2), (3, 4), (5, 6))
        program = read_commscheduler_xml(export_commscheduler_xml(padded.plan))
        self.assertEqual(program.stats.input_chunks, (6, 6, 6))
        self.assertEqual(program.stats.output_chunks, (6, 6, 6))
        result = replay_padded_message(padded.layout, program, inputs, element_bytes=2)
        self.assertEqual(result.message_bytes, 12)
        self.assertEqual(result.values, ((), (), (1, 2, 3, 4, 5, 6)))
        self.assertEqual(result.origins, original.output_sources)

    def test_scatter_packs_zeros_and_ignores_local_tail_values(self):
        request = stock_request("scatter", 3, root=2)
        padded = pad_custom_plan(compile_plan(Topology.preset("complete", 3), request))
        inputs = ((), (), (31, 32, 41, 42, 51, 52))
        packed = pack_padded_inputs(padded.layout, inputs, elements_per_chunk=2)
        self.assertEqual(packed, ((0,) * 6, (0,) * 6, inputs[2]))
        xml = read_commscheduler_xml(export_commscheduler_xml(padded.plan))
        replayed = replay_padded_message(
            padded.layout, xml, inputs, elements_per_chunk=2
        )
        self.assertEqual(replayed.values, ((31, 32), (41, 42), (51, 52)))
        self.assertEqual(replayed.origins, _expected_origins(request, 2))
        self.assertEqual(replayed.message_bytes, 24)
        self.assertEqual(
            padded.layout.padded_request.output_sources[2][1:],
            ((Slot(2, 1),), (Slot(2, 2),)),
        )
        self.assertEqual(
            unpack_padded_outputs(
                padded.layout,
                tuple(row + (99,) * 4 for row in replayed.values),
                elements_per_chunk=2,
            ),
            replayed.values,
        )

    def test_reorders_repeated_root_lanes_and_preserves_empty_rows(self):
        kinds = ("multiroot-gather", "multiroot-scatter", "multiroot-broadcast")
        for kind in kinds:
            with self.subTest(kind=kind):
                request = stock_request(kind, 4, 2, roots=(3, 0, 3))
                inputs = tuple(
                    tuple(100 * rank + offset for offset in range(chunks * 3))
                    for rank, chunks in enumerate(request.input_counts)
                )
                padded = pad_custom_plan(
                    compile_plan(Topology.preset("complete", 4), request)
                )
                layout = read_padded_layout(padded_layout_document(padded.layout))
                self.assertEqual(layout, padded.layout)
                program = read_commscheduler_xml(
                    export_commscheduler_xml(padded.plan, reuse_scratch=True)
                )
                result = replay_padded_message(
                    layout, program, inputs, elements_per_chunk=3
                )
                self.assertEqual(result.values, _logical_values(request, inputs, 3))
                self.assertEqual(result.origins, _expected_origins(request, 3))

    def test_single_rank_uses_host_for_nontrivial_local_sums_and_reordering(self):
        request = CustomRequest((3,), (((Slot(0, 2),), (Slot(0, 0), Slot(0, 1))),))
        plan = compile_plan(Topology(1, ()), request)
        padded = pad_custom_plan(plan)
        self.assertTrue(padded.layout.host_only)
        with self.assertRaisesRegex(ValueError, "single-rank"):
            export_commscheduler_xml(padded.plan)
        with self.assertRaisesRegex(ValueError, "uniform-buffer Plan"):
            replay_padded_message(padded.layout, plan, ((4, 5, 6),))
        result = replay_padded_message(
            padded.layout,
            padded.plan,
            ((11, 15, 21, 30, 31, 35),),
            elements_per_chunk=2,
        )
        self.assertEqual(result.program_name, "host")
        self.assertEqual(result.values, ((31, 35, 32, 45),))
        self.assertEqual(result.origins, _expected_origins(request, 2))

    def test_example_is_canonical_and_tampered_manifest_is_declined(self):
        example = (
            Path(__file__).resolve().parents[1]
            / "examples"
            / "padded-gather-layout.json"
        )
        document = json.loads(example.read_text())
        layout = read_padded_layout(document)
        self.assertEqual(layout.logical_request, stock_request("gather", 3, root=2))
        self.assertEqual(padded_layout_document(layout), document)
        with self.assertRaisesRegex(ValueError, "does not match the logical request"):
            read_padded_layout(document | {"buffer_chunks": 2})
        with self.assertRaisesRegex(ValueError, "expected padded layout format"):
            read_padded_layout(document | {"format": "v1"})

    def test_plan_and_layout_resource_limits_and_validation(self):
        old_request = Request("allgather", 1)
        with self.assertRaisesRegex(TypeError, "padding requires a CustomRequest"):
            PaddedLayout(old_request)
        with self.assertRaisesRegex(TypeError, "padding requires a Plan"):
            pad_custom_plan(old_request)
        with self.assertRaisesRegex(TypeError, "Plan with a CustomRequest"):
            pad_custom_plan(compile_plan(Topology.preset("ring", 2), old_request))
        for counts in ((32_769, 0), (1,) * 1025):
            with (
                self.subTest(counts=len(counts)),
                self.assertRaisesRegex(ValueError, "runtime limit"),
            ):
                PaddedLayout(
                    CustomRequest(
                        counts, (((Slot(0, 0),),),) + ((),) * (len(counts) - 1)
                    )
                )
        with self.assertRaisesRegex(ValueError, "padded layout exceeds .*work items"):
            PaddedLayout(CustomRequest((20_000, 0, 0), (((Slot(0, 0),),), (), ())))

        original = stock_request("gather", 2, root=0)
        plan = compile_plan(Topology.preset("ring", 2), original)
        with self.assertRaisesRegex(ValueError, "padding exceeds the budget"):
            pad_custom_plan(plan, max_work_items=1)
        invalid = Plan(plan.topology, original, (), ((0, 0), ()))
        with self.assertRaisesRegex(ValueError, "incorrect collective provenance"):
            pad_custom_plan(invalid)

    def test_replay_checks_width_capacity_and_xml_matching(self):
        request = stock_request("reduce", 3, root=2)
        topology = Topology.preset("complete", 3)
        padded = pad_custom_plan(compile_plan(topology, request))
        expected = ((), (), (12,))
        self.assertEqual(replay_plan(padded.plan, ((3,), (4,), (5,))).values[2], (12,))
        parsed = read_commscheduler_xml(export_commscheduler_xml(padded.plan, max_bytes=8))
        self.assertEqual(
            replay_padded_message(padded.layout, parsed, ((3,), (4,), (5,))).values,
            expected,
        )
        with self.assertRaisesRegex(ValueError, "outside the runtime XML byte window"):
            replay_padded_message(
                padded.layout, parsed, ((3, 6), (4, 7), (5, 8)), elements_per_chunk=2
            )
        with self.assertRaisesRegex(ValueError, "element_bytes"):
            replay_padded_message(
                padded.layout, parsed, ((3,), (4,), (5,)), element_bytes=3
            )
        with self.assertRaisesRegex(ValueError, "parsed XML program"):
            replay_padded_message(padded.layout, padded.plan, ((3,), (4,), (5,)))
        with self.assertRaisesRegex(TypeError, "host packing requires a PaddedLayout"):
            pack_padded_inputs(request, ((3,), (4,), (5,)))
        with self.assertRaisesRegex(ValueError, "elements per chunk"):
            pack_padded_inputs(padded.layout, ((3,), (4,), (5,)), elements_per_chunk=0)
        with self.assertRaisesRegex(ValueError, "padding exceeds the budget"):
            pack_padded_inputs(padded.layout, ((3,), (4,), (5,)), max_work_items=2)
        with self.assertRaisesRegex(ValueError, "requires 2 runtime input values"):
            pack_padded_inputs(
                padded.layout, ((3, 6), (4,), (5, 8)), elements_per_chunk=2
            )

        foreign = stock_request("scan", 3)
        wrong = read_commscheduler_xml(export_commscheduler_xml(compile_plan(topology, foreign)))
        with self.assertRaisesRegex(ValueError, "incorrect collective provenance"):
            replay_padded_message(padded.layout, wrong, ((3,), (4,), (5,)))

    def test_physical_padding_does_not_require_transfers_of_fillers(self):
        layout = PaddedLayout(stock_request("scatter", 2, root=0))
        plan = compile_plan(Topology.preset("line", 2), layout.logical_request)
        padded = pad_custom_plan(plan)
        program = read_commscheduler_xml(export_commscheduler_xml(padded.plan))
        self.assertEqual(
            sum(link[3] for link in program.stats.traffic), validate(plan).transfers
        )
        physical_inputs = pack_padded_inputs(layout, ((7, 8), ()))
        physical = replay_runtime_program(
            program, physical_inputs, request=layout.padded_request
        )
        self.assertEqual(physical.values, ((7, 8), (8, 0)))
        self.assertEqual(unpack_padded_outputs(layout, physical.values), ((7,), (8,)))

    def test_large_output_tails_lower_to_bounded_contiguous_copies(self):
        request = stock_request("scatter", 2, 300, root=0)
        topology = Topology.preset("line", 2, capacity=300)
        plan = pad_custom_plan(compile_plan(topology, request))
        xml = read_commscheduler_xml(export_commscheduler_xml(plan.plan))
        self.assertEqual(plan.layout.buffer_chunks, 600)
        self.assertLessEqual(max(xml.stats.instructions), 14)
        echoed = replay_padded_message(plan.layout, xml, (tuple(range(600)), ()))
        self.assertEqual(echoed.values, (tuple(range(300)), tuple(range(300, 600))))
