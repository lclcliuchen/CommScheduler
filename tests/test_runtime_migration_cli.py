import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as XML

from test_cli import command
from test_runtime_batch_migration import _line_exchange

from commscheduler import CustomRequest, Request, Slot, Topology, compile_plan, export_commscheduler_xml
from commscheduler.io import custom_collective_document

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class RuntimeMigrationCLITests(unittest.TestCase):
    def test_explicit_batch_splitting_supports_the_exported_forwarding_case(self):
        document = _line_exchange()
        args = ("relabel-xml", "-", "--mapping", 1, 2, 3, 0, "--format", "bundle")
        incompatible = command(*args, stdin=document)
        self.assertEqual(incompatible.returncode, 2)
        self.assertIn("spans reordered peer segments", incompatible.stderr)
        moved = command(*args, "--split-batches", stdin=document)
        self.assertEqual(moved.returncode, 0, moved.stderr)
        bundle = json.loads(moved.stdout)
        self.assertGreater(bundle["split_instructions"], 0)
        self.assertEqual(bundle["source_to_target"], [1, 2, 3, 0])
        checked = command("check-xml", "-", stdin=bundle["xml"])
        self.assertEqual(checked.returncode, 0, checked.stderr)
        selective = command(*args, "--split-crossings", stdin=document)
        self.assertEqual(selective.returncode, 0, selective.stderr)
        self.assertEqual(json.loads(selective.stdout)["split_instructions"], 2)
        conflict = command(
            *args, "--split-batches", "--split-crossings", stdin=document
        )
        self.assertEqual(conflict.returncode, 2)

    def test_move_xml_from_stdin_and_preserve_previous_file_on_failed_validation(self):
        graph = Topology.preset("ring", 3)
        document = export_commscheduler_xml(compile_plan(graph, Request("allgather", 2)))
        with TemporaryDirectory() as folder:
            output = Path(folder) / "moved.xml"
            result = command(
                "relabel-xml", "-", "--mapping", 2, 0, 1, "-o", output, stdin=document
            )
            self.assertEqual((result.returncode, result.stdout), (0, ""), result.stderr)
            saved = output.read_text(encoding="utf-8")
            self.assertEqual(
                XML.fromstring(saved).attrib, XML.fromstring(document).attrib
            )
            checked = command("check-xml", output)
            self.assertEqual(checked.returncode, 0, checked.stderr)
            self.assertEqual(json.loads(checked.stdout)["output_chunks"], [6, 6, 6])
            invalid = command(
                "relabel-xml", "-", "--mapping", 2, 0, 0, "-o", output, stdin=document
            )
            self.assertEqual(invalid.returncode, 2)
            self.assertIn("rank mapping must be a permutation", invalid.stderr)
            self.assertEqual(output.read_text(encoding="utf-8"), saved)

    def test_bundle_relocates_the_custom_contract_and_preserves_its_write_opt_in(self):
        original = CustomRequest((1, 1), ((), ((Slot(0, 0), Slot(1, 0)),)))
        result = command(
            "relabel-xml",
            _EXAMPLES / "mutable-custom-sum.xml",
            "--mapping",
            1,
            0,
            "--spec",
            "-",
            "--allow-input-writes",
            "--format",
            "bundle",
            stdin=json.dumps(custom_collective_document(original)),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        bundle = json.loads(result.stdout)
        self.assertEqual(bundle["format"], "commscheduler.runtime-rank-migration/v1")
        self.assertEqual(bundle["source_to_target"], [1, 0])
        self.assertTrue(bundle["allow_input_writes"])
        with TemporaryDirectory() as folder:
            spec = Path(folder) / "contract.json"
            inputs = Path(folder) / "inputs.json"
            spec.write_text(json.dumps(bundle["spec"]), encoding="utf-8")
            inputs.write_text("[[8], [13]]", encoding="utf-8")
            replayed = command(
                "replay-xml",
                "-",
                "--inputs",
                inputs,
                "--spec",
                spec,
                "--allow-input-writes",
                stdin=bundle["xml"],
            )
        self.assertEqual(replayed.returncode, 0, replayed.stderr)
        self.assertEqual(json.loads(replayed.stdout)["values"], [[21], []])
        invalid = command("relabel-xml", "-", "--mapping", 1, 0, "--spec", "-")
        self.assertEqual(invalid.returncode, 2)
        self.assertIn("only one input document", invalid.stderr)
