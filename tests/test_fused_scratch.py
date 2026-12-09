import json
import sys
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as XML

from test_cli import command

from commscheduler import (
    FusedReductionTrace,
    RankGroup,
    ReceiveCopy,
    ReceiveReduce,
    Request,
    ScratchAllocationError,
    Slot,
    Topology,
    expand_fused_reduction,
    export_fused_reduction_xml,
    fused_reduction_document,
    read_commscheduler_xml,
    verify_runtime_replay,
)


def serial_fused_star(lanes=1):
    ranks = 5
    reductions = tuple(
        tuple(
            ReceiveReduce(
                lane,
                Slot(rank, lane),
                Slot(0, lanes * (rank - 1) + lane),
                Slot(0, lanes * rank + lane),
                wire_round=lane,
            )
            for lane in range(lanes)
        )
        for rank in range(1, ranks)
    )
    root_results = tuple(lanes * (ranks - 1) + lane for lane in range(lanes))
    leaf_results = tuple(lanes + lane for lane in range(lanes))
    broadcast = tuple(
        ReceiveCopy(
            lane,
            Slot(0, root_results[lane]),
            Slot(rank, leaf_results[lane]),
            wire_round=lane,
        )
        for lane in range(lanes)
        for rank in range(1, ranks)
    )
    return FusedReductionTrace(
        Topology.preset("complete", ranks),
        Request("allreduce", lanes),
        (*reductions, broadcast),
        (root_results,) + (leaf_results,) * (ranks - 1),
        tuple(RankGroup(rank, (rank,)) for rank in range(ranks)),
    )


def branching_fused_star():
    trace = serial_fused_star()
    phases = (
        trace.steps[0],
        (
            ReceiveReduce(0, Slot(4, 0), Slot(0, 1), Slot(0, 2)),
            ReceiveReduce(0, Slot(0, 1), Slot(4, 0), Slot(4, 1)),
        ),
        (ReceiveReduce(0, Slot(2, 0), Slot(0, 2), Slot(0, 3)),),
        (ReceiveReduce(0, Slot(3, 0), Slot(0, 3), Slot(0, 4)),),
        (*trace.steps[-1][:-1], ReceiveCopy(0, Slot(0, 4), Slot(4, 2))),
    )
    return FusedReductionTrace(
        trace.topology,
        trace.request,
        phases,
        ((4,), (1,), (1,), (1,), (2,)),
        trace.hosts,
    )


class FusedScratchTests(unittest.TestCase):
    def test_reuses_retired_fused_accumulators_and_preserves_live_operands(self):
        trace = serial_fused_star()
        source = expand_fused_reduction(trace)
        operands = ((2, -7), (3, -11), (5, -13), (7, -17), (11, -19))
        original = export_fused_reduction_xml(trace, channels=2)
        exact = export_fused_reduction_xml(
            trace, channels=2, exact_scratch=True, max_scratch_slots=2
        )
        greedy = export_fused_reduction_xml(
            trace, channels=2, reuse_scratch=True, max_scratch_slots=2
        )
        original_program, exact_program = map(read_commscheduler_xml, (original, exact))
        self.assertEqual(original_program.stats.scratch_chunks, (3, 0, 0, 0, 0))
        self.assertEqual(exact_program.stats.scratch_chunks, (2, 0, 0, 0, 0))
        self.assertEqual(exact, greedy)
        self.assertEqual(exact_program.stats.traffic, original_program.stats.traffic)
        self.assertEqual(
            exact_program.stats.instructions, original_program.stats.instructions
        )
        checked = verify_runtime_replay(
            source, exact_program, operands, elements_per_chunk=2, dtype="int32"
        )
        self.assertEqual(checked.runtime.values, ((28, -67),) * 5)
        self.assertEqual(checked.runtime.origins, checked.reference.origins)

        steps = XML.fromstring(exact).findall("./gpu[@id='0']/tb/step[@type='rrc']")
        self.assertEqual(len(steps), 4)
        for step in steps:
            source_address = (step.get("srcbuf"), step.get("srcoff"))
            target_address = (step.get("dstbuf"), step.get("dstoff"))
            self.assertNotEqual(source_address, target_address)

    def test_uniform_fused_lanes_exceed_integer_solver_model_without_optional_solver(
        self,
    ):
        trace = serial_fused_star(lanes=160)
        original = read_commscheduler_xml(export_fused_reduction_xml(trace))
        self.assertEqual(original.stats.scratch_chunks, (480, 0, 0, 0, 0))
        with patch.dict(sys.modules, {"z3": None}):
            xml = export_fused_reduction_xml(
                trace,
                exact_scratch=True,
                max_scratch_slots=162,
                scratch_timeout_ms=3000,
            )
            with self.assertRaisesRegex(ScratchAllocationError, "proven bound of 162"):
                export_fused_reduction_xml(
                    trace, exact_scratch=True, max_scratch_slots=161
                )
        runtime = read_commscheduler_xml(xml)
        self.assertEqual(runtime.stats.scratch_chunks, (162, 0, 0, 0, 0))
        inputs = tuple(tuple(rank + lane for lane in range(160)) for rank in range(5))
        checked = verify_runtime_replay(
            expand_fused_reduction(trace),
            runtime,
            inputs,
            dtype="int32",
            max_work_items=4_000_000,
        )
        self.assertEqual(
            checked.runtime.values, (tuple(10 + lane * 5 for lane in range(160)),) * 5
        )

    def test_fused_cap_applies_to_default_storage_and_exact_proof(self):
        trace = serial_fused_star()
        with self.assertRaisesRegex(ValueError, "rank 0 needs 3"):
            export_fused_reduction_xml(trace, max_scratch_slots=2)
        with self.assertRaisesRegex(
            ScratchAllocationError, "rank 0.*proven bound of 2"
        ) as error:
            export_fused_reduction_xml(trace, exact_scratch=True, max_scratch_slots=1)
        self.assertEqual(error.exception.reason, "infeasible")

    def test_fused_xml_command_accepts_the_same_scratch_options(self):
        trace = json.dumps(fused_reduction_document(serial_fused_star()))
        completed = command(
            "export-fused",
            "-",
            "--exact-scratch",
            "--scratch-timeout-ms",
            2000,
            "--max-scratch-slots",
            2,
            stdin=trace,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(
            read_commscheduler_xml(completed.stdout).stats.scratch_chunks, (2, 0, 0, 0, 0)
        )
        schedule = command(
            "export-fused", "-", "--format", "schedule", "--reuse-scratch", stdin=trace
        )
        self.assertEqual(schedule.returncode, 2)
        self.assertIn("require --format commscheduler-xml", schedule.stderr)

    def test_fused_accumulator_chain_can_reuse_the_output_without_scratch(self):
        trace = serial_fused_star()
        xml = export_fused_reduction_xml(
            trace, accumulate_in_output=True, max_scratch_slots=0
        )
        program = read_commscheduler_xml(xml)
        original = read_commscheduler_xml(export_fused_reduction_xml(trace))
        self.assertEqual(program.stats.scratch_chunks, (0,) * 5)
        self.assertEqual(program.stats.traffic, original.stats.traffic)
        self.assertEqual(program.stats.instructions, original.stats.instructions)
        root_steps = XML.fromstring(xml).findall("./gpu[@id='0']/tb/step[@type='rrc']")
        self.assertEqual(
            [step.get("srcbuf") for step in root_steps], ["i", "o", "o", "o"]
        )
        self.assertEqual([step.get("dstbuf") for step in root_steps], ["o"] * 4)
        self.assertFalse(program.stats.mutates_inputs)
        checked = verify_runtime_replay(
            expand_fused_reduction(trace),
            program,
            ((2,), (3,), (5,), (7,), (11,)),
            dtype="int32",
        )
        self.assertEqual(checked.runtime.values, ((28,),) * 5)

    def test_fused_cli_can_accumulate_in_output_under_zero_scratch_cap(self):
        request = json.dumps(fused_reduction_document(serial_fused_star()))
        xml = command(
            "export-fused",
            "-",
            "--accumulate-in-output",
            "--max-scratch-slots",
            0,
            stdin=request,
        )
        self.assertEqual(xml.returncode, 0, xml.stderr)
        self.assertEqual(read_commscheduler_xml(xml.stdout).stats.scratch_chunks, (0,) * 5)
        schedule = command(
            "export-fused",
            "-",
            "--format",
            "schedule",
            "--accumulate-in-output",
            stdin=request,
        )
        self.assertEqual(schedule.returncode, 2)
        self.assertIn("require --format commscheduler-xml", schedule.stderr)

    def test_output_accumulation_keeps_a_version_sent_to_a_peer(self):
        trace = branching_fused_star()
        xml = export_fused_reduction_xml(
            trace, accumulate_in_output=True, exact_scratch=True
        )
        self.assertEqual(read_commscheduler_xml(xml).stats.scratch_chunks, (1, 0, 0, 0, 1))
        outbound = XML.fromstring(xml).findall(
            "./gpu[@id='0']/tb[@send='4']/step[@type='s']"
        )
        self.assertEqual([step.get("srcbuf") for step in outbound], ["s", "o"])
        operands = ((2, -7), (3, -11), (5, -13), (7, -17), (11, -19))
        checked = verify_runtime_replay(
            expand_fused_reduction(trace),
            read_commscheduler_xml(xml),
            operands,
            elements_per_chunk=2,
            dtype="int32",
        )
        self.assertEqual(checked.runtime.values, ((28, -67),) * 5)
        self.assertEqual(checked.runtime.origins, checked.reference.origins)
        with self.assertRaisesRegex(
            ScratchAllocationError, "rank 0.*proven bound of 1"
        ):
            export_fused_reduction_xml(
                trace,
                accumulate_in_output=True,
                exact_scratch=True,
                max_scratch_slots=0,
            )
