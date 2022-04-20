import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from test_cli import command
from test_fused_scratch import serial_fused_star

from msccl import (
    Request,
    ScratchAllocationError,
    Topology,
    compile_plan,
    export_fused_reduction_xml,
    export_msccl_xml,
    fused_reduction_document,
    read_msccl_xml,
)
from msccl.io import plan_document


def _reservation(xml):
    stats = read_msccl_xml(xml).stats
    return tuple(
        stats.max_bytes * slots // stats.chunks_per_loop
        for slots in stats.scratch_chunks
    )


class ScratchByteBudgetTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("z3"), "exact scratch allocation requires z3-solver")
    def test_fractional_reservation_uses_legacy_integer_floor(self):
        plan = compile_plan(
            Topology.preset("line", 4, capacity=2), Request("reduce-scatter", 3)
        )
        options = {"channels": 2, "max_bytes": 97, "exact_scratch": True}
        xml = export_msccl_xml(plan, max_scratch_bytes=145, **options)
        self.assertEqual(_reservation(xml), (24, 145, 137, 24))
        with self.assertRaisesRegex(
            ScratchAllocationError, "reservation limit of 144 bytes"
        ) as error:
            export_msccl_xml(plan, max_scratch_bytes=144, **options)
        self.assertEqual(error.exception.reason, "infeasible")
        with self.assertRaisesRegex(ScratchAllocationError, "scratch budget of 17"):
            export_msccl_xml(
                plan, max_scratch_bytes=145, max_scratch_slots=17, **options
            )

    def test_fused_export_uses_its_declared_message_window(self):
        trace = serial_fused_star()
        base = {"max_bytes": 11, "reuse_scratch": True}
        self.assertEqual(
            _reservation(
                export_fused_reduction_xml(trace, max_scratch_bytes=22, **base)
            ),
            (22, 0, 0, 0, 0),
        )
        with self.assertRaisesRegex(
            ValueError, "budget of 1.*reservation limit of 21 bytes"
        ):
            export_fused_reduction_xml(trace, max_scratch_bytes=21, **base)
        self.assertEqual(
            _reservation(
                export_fused_reduction_xml(
                    trace, max_scratch_bytes=0, accumulate_in_output=True, **base
                )
            ),
            (0, 0, 0, 0, 0),
        )

    def test_byte_budget_uses_the_clamped_low_latency_window(self):
        plan = compile_plan(Topology.preset("line", 2), Request("allreduce", 1))
        options = {"protocol": "LL128", "max_bytes": 1 << 40}
        original = export_msccl_xml(plan, **options)
        stats = read_msccl_xml(original).stats
        self.assertLess(stats.max_bytes, options["max_bytes"])
        reservation = max(_reservation(original))
        self.assertGreater(reservation, 0)
        self.assertEqual(
            export_msccl_xml(plan, max_scratch_bytes=reservation, **options), original
        )
        with self.assertRaisesRegex(ValueError, "reservation limit"):
            export_msccl_xml(plan, max_scratch_bytes=reservation - 1, **options)

    def test_invalid_reservation_budget_rejected_even_for_a_local_plan(self):
        plan = compile_plan(Topology.preset("complete", 1), Request("allreduce", 2))
        for invalid in (-1, True, 1 << 64, "10"):
            with (
                self.subTest(invalid=invalid),
                self.assertRaisesRegex(ValueError, "unsigned 64-bit integer"),
            ):
                export_msccl_xml(plan, max_scratch_bytes=invalid)
        self.assertEqual(
            export_msccl_xml(plan, max_scratch_bytes=0), export_msccl_xml(plan)
        )

    @unittest.skipUnless(find_spec("z3"), "exact scratch allocation requires z3-solver")
    def test_cli_applies_byte_budget_before_publishing_the_xml(self):
        plan = compile_plan(
            Topology.preset("line", 4, capacity=2), Request("reduce-scatter", 3)
        )
        document = json.dumps(plan_document(plan))
        options = (
            "export",
            "-",
            "--format",
            "msccl-xml",
            "--channels",
            2,
            "--exact-scratch",
            "--max-bytes",
            97,
        )
        with TemporaryDirectory() as directory:
            output = Path(directory) / "bounded.xml"
            result = command(
                *options, "--max-scratch-bytes", 145, "-o", output, stdin=document
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            saved = output.read_text(encoding="utf-8")
            self.assertEqual(max(_reservation(saved)), 145)
            denied = command(
                *options, "--max-scratch-bytes", 144, "-o", output, stdin=document
            )
            self.assertEqual(denied.returncode, 2)
            self.assertIn("reservation limit of 144 bytes", denied.stderr)
            self.assertEqual(output.read_text(encoding="utf-8"), saved)

        incompatible = command(
            "export", "-", "--format", "csv", "--max-scratch-bytes", 145, stdin=document
        )
        self.assertEqual(incompatible.returncode, 2)
        self.assertIn(
            "--max-scratch-bytes requires msccl-xml format", incompatible.stderr
        )

    def test_fused_cli_checks_byte_budget_with_scratch_reuse(self):
        trace = json.dumps(fused_reduction_document(serial_fused_star()))
        options = ("export-fused", "-", "--reuse-scratch", "--max-bytes", 11)
        allowed = command(*options, "--max-scratch-bytes", 22, stdin=trace)
        self.assertEqual(allowed.returncode, 0, allowed.stderr)
        self.assertEqual(max(_reservation(allowed.stdout)), 22)
        denied = command(*options, "--max-scratch-bytes", 21, stdin=trace)
        self.assertEqual(denied.returncode, 2)
        self.assertIn("reservation limit of 21 bytes", denied.stderr)
