import json
import shutil
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from commscheduler.__main__ import main
from commscheduler.catalog import load_runtime_catalog
from commscheduler.catalog_capacity import capacity_document
from commscheduler.catalog_memory import scratch_document

_SOURCE = Path(__file__).resolve().parents[1] / "examples" / "runtime-catalog"


class CatalogMemoryCommandTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.assets = Path(temp.name) / "input"
        shutil.copytree(_SOURCE, self.assets)
        self.path = self.assets / "catalog.json"

    def invoke(self, *args, command="catalog-memory"):
        output, error = StringIO(), StringIO()
        before = {f.name: f.read_bytes() for f in self.assets.iterdir() if f.is_file()}
        with redirect_stdout(output), redirect_stderr(error):
            status = 0
            try:
                main([command, str(self.path), *args])
            except SystemExit as stopped:
                status = stopped.code
        after = {f.name: f.read_bytes() for f in self.assets.iterdir() if f.is_file()}
        self.assertEqual(before, after)
        return status, output.getvalue(), error.getvalue()

    def test_compact_command_publishes_under_limits_and_refuses_replacement(self):
        destination = self.assets.parent / "output"
        options = [
            str(destination),
            "--rank-limit",
            "1",
            "31",
            "--max-scratch-bytes",
            "64",
        ]
        self.assertEqual(self.invoke(*options, command="compact-catalog"), (0, "", ""))
        target = destination / "catalog.json"
        result = scratch_document(load_runtime_catalog(target))
        self.assertEqual(result["communicators"][0]["total_reserved_bytes"], 95)
        before = target.read_bytes()
        self.assertEqual(self.invoke(*options, command="compact-catalog")[0], 2)
        self.assertEqual(before, target.read_bytes())

    def test_compact_command_refuses_lossy_or_ambiguous_limits(self):
        destination = self.assets.parent / "output"
        for limits, pattern in (
            (["--rank-limit", "1", "30"], "rank 1 needs 31"),
            (
                ["--rank-limit", "0", "128", "--rank-limit", "0", "64"],
                "duplicate scratch",
            ),
        ):
            code, output, error = self.invoke(
                str(destination), *limits, command="compact-catalog"
            )
            self.assertEqual((code, output), (2, ""))
            self.assertIn(pattern, error)
            self.assertFalse(destination.exists())

    def test_capacity_distinguishes_tight_and_original_reservations(self):
        args = ["--ranks", "2", "--max-scratch-bytes", "64", "--rank-limit", "1", "31"]
        self.assertEqual(self.invoke(*args)[0], 1)
        code, report, error = self.invoke(*args, command="catalog-capacity")
        self.assertEqual((code, error), (0, ""))
        expected = capacity_document(
            load_runtime_catalog(self.path),
            ranks=2,
            max_scratch_bytes=64,
            rank_limits={1: 31},
        )
        self.assertEqual(json.loads(report), expected)

    def test_capacity_insufficient_budget_still_emits_report(self):
        code, report, error = self.invoke(
            "--max-scratch-bytes", "12", command="catalog-capacity"
        )
        self.assertEqual((code, error), (1, ""))
        self.assertFalse(json.loads(report)["fits"])

    def test_invalid_capacity_limit_is_an_input_error(self):
        code, report, error = self.invoke(
            "--rank-limit", "0", "64", command="catalog-capacity"
        )
        self.assertEqual((code, report), (2, ""))
        self.assertIn("explicit", error)

    def test_json_default_and_budget_success(self):
        for options in ([], ["--max-scratch-bytes", "128"]):
            status, output, error = self.invoke(*options)
            self.assertEqual((status, error), (0, ""))
            report = json.loads(output)
            self.assertTrue(report["fits"])
            self.assertEqual(report["communicators"][0]["peak_rank_bytes"], 128)

    def test_full_report_printed_on_budget_failure(self):
        status, output, error = self.invoke(
            "--ranks",
            "2",
            "--max-scratch-bytes",
            "110",
            "--rank-limit",
            "0",
            "101",
            "--rank-limit",
            "1",
            "53",
        )
        self.assertEqual((status, error), (1, ""))
        expected = scratch_document(
            load_runtime_catalog(self.path),
            ranks=2,
            max_scratch_bytes=110,
            rank_limits={0: 101, 1: 53},
        )
        self.assertEqual(json.loads(output), expected)
        rows = expected["communicators"][0]["by_rank"]
        self.assertEqual([row["excess_bytes"] for row in rows], [27, 11])

    def test_reject_invalid_arguments_without_partial_json(self):
        for args, message in [
            (["--ranks", "4"], "no programs"),
            (["--max-scratch-bytes", "-1"], "unsigned"),
            (["--rank-limit", "0", "60"], "explicit"),
            (
                ["--ranks", "2", "--rank-limit", "0", "64", "--rank-limit", "0", "96"],
                "duplicate",
            ),
            (["--ranks", "2", "--rank-limit", "2", "64"], "outside"),
        ]:
            with self.subTest(args=args):
                status, output, error = self.invoke(*args)
                self.assertEqual((status, output), (2, ""))
                self.assertIn(message, error)

    def test_all_catalog_assets_are_checked_before_filtering(self):
        with (self.assets / "basic.xml").open("ab") as target:
            target.write(b"\n")
        status, output, error = self.invoke("--ranks", "3")
        self.assertEqual((status, output), (2, ""))
        self.assertIn("digest mismatch", error)
