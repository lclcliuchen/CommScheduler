import json
import unittest
from xml.etree import ElementTree as XML

from test_cli import command

from msccl import (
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
    read_msccl_xml,
    verify_runtime_replay,
)


def serial_fused_star():
    ranks = 5
    root_result = Slot(0, ranks - 1)
    reductions = tuple(
        (ReceiveReduce(0, Slot(rank, 0), Slot(0, rank - 1), Slot(0, rank)),)
        for rank in range(1, ranks)
    )
    broadcast = tuple(
        ReceiveCopy(0, root_result, Slot(rank, 1)) for rank in range(1, ranks)
    )
    return FusedReductionTrace(
        Topology.preset("complete", ranks),
        Request("allreduce", 1),
        (*reductions, broadcast),
        ((root_result.index,), *((1,),) * (ranks - 1)),
        tuple(RankGroup(rank, (rank,)) for rank in range(ranks)),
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
        original_program, exact_program = map(read_msccl_xml, (original, exact))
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
            read_msccl_xml(completed.stdout).stats.scratch_chunks, (2, 0, 0, 0, 0)
        )
        schedule = command(
            "export-fused", "-", "--format", "schedule", "--reuse-scratch", stdin=trace
        )
        self.assertEqual(schedule.returncode, 2)
        self.assertIn("require --format msccl-xml", schedule.stderr)
