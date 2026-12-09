import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from test_cli import command
from test_runtime_mutable import _legacy_reduce_scatter
from test_runtime_reader import _document

from commscheduler import Request, Topology, compile_plan, export_commscheduler_xml


class StockLaunchCLITests(unittest.TestCase):
    def test_catalog_preflight_reports_the_selected_program_and_shared_scratch(self):
        args = (
            "check-stock-launch",
            "allreduce",
            "--ranks",
            2,
            "--dtype",
            "int32",
            "--catalog",
            "examples/runtime-catalog/catalog.json",
            "--count",
        )
        selected = command(*args, 8)
        self.assertEqual(selected.returncode, 0, selected.stderr)
        report = json.loads(selected.stdout)
        self.assertEqual(report["catalog_entry"], "wide")
        self.assertEqual(report["catalog_registered_scratch_bytes"], [128, 64])
        self.assertEqual(
            [rank["registered_scratch_bytes"] for rank in report["by_rank"]], [64, 64]
        )
        self.assertEqual(
            [rank["scratch_bytes"] for rank in report["by_rank"]], [16, 16]
        )
        missed = command(*args, 16)
        self.assertEqual(missed.returncode, 2, missed.stderr)
        self.assertIn("no stock catalog program is compatible", missed.stderr)

    def test_inplace_rank_pointers_and_failed_alignment_leave_report_intact(self):
        plan = compile_plan(Topology.preset("ring", 3), Request("allgather", 2))
        xml = export_commscheduler_xml(plan, protocol="LL128", inplace=True, compact=True)
        with TemporaryDirectory() as folder:
            report = Path(folder) / "call.json"
            flags = (
                "check-stock-launch",
                "allgather",
                "--ranks",
                3,
                "--dtype",
                "float16",
                "--inplace",
                "--protocol",
                "LL128",
                "--xml",
                "-",
                "-o",
                report,
            )
            result = command(*flags, "--count", 8, stdin=xml)
            self.assertEqual((result.returncode, result.stdout), (0, ""), result.stderr)
            previous = report.read_bytes()
            body = json.loads(previous)
            self.assertEqual(body["format"], "commscheduler.stock-launch/v1")
            self.assertEqual(body["entry_point"], "ncclAllGather")
            self.assertEqual(body["message_bytes"], 48)
            self.assertEqual(
                (body["selection_count"], body["selection_unit"]), (48, "bytes")
            )
            self.assertEqual(
                [rank["send_offset_bytes"] for rank in body["by_rank"]], [0, 16, 32]
            )
            self.assertEqual(
                [rank["allocation_bytes"] for rank in body["by_rank"]], [[48]] * 3
            )
            invalid = command(*flags, "--count", 7, stdin=xml)
            self.assertEqual(invalid.returncode, 2, invalid.stderr)
            self.assertIn("do not divide evenly", invalid.stderr)
            self.assertEqual(report.read_bytes(), previous)

    def test_checked_stock_input_writes_and_single_stdin_are_explicit(self):
        xml = _document(_legacy_reduce_scatter())
        args = (
            "check-stock-launch",
            "reduce-scatter",
            "--ranks",
            3,
            "--count",
            4,
            "--element-bytes",
            4,
            "--xml",
            "-",
        )
        denied = command(*args, stdin=xml)
        self.assertEqual(denied.returncode, 2, denied.stderr)
        self.assertIn("may not write its input buffer", denied.stderr)
        allowed = command(*args, "--allow-input-writes", stdin=xml)
        self.assertEqual(allowed.returncode, 0, allowed.stderr)
        self.assertEqual(
            [
                rank["written_input_chunks"]
                for rank in json.loads(allowed.stdout)["by_rank"]
            ],
            [[0], [1], [2]],
        )
        reads = command(*args, "--topology", "-")
        self.assertEqual(reads.returncode, 2, reads.stderr)
        self.assertIn("only one input document", reads.stderr)
