import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from test_cli import command
from test_fabric_replacement import RETIRED, SPARE, spare_fixture

from commscheduler import composed_fabric_document
from commscheduler.io import plan_document

_BINDING = ("--replace-device", RETIRED.host, RETIRED.device, SPARE.host, SPARE.device)


def _inputs(parent, source, target, plan):
    paths = tuple(parent / f"{name}.json" for name in ("plan", "source", "target"))
    for path, value in zip(
        paths,
        (
            plan_document(plan),
            composed_fabric_document(source),
            composed_fabric_document(target),
        ),
        strict=True,
    ):
        path.write_text(json.dumps(value), encoding="utf-8")
    return paths


class FabricReplacementCliTests(unittest.TestCase):
    def test_equivalent_spare_reports_the_checked_mapping_and_rejects_duplicate_flags(
        self,
    ):
        plan, source, _ = spare_fixture()
        target = replace(source, locations=(*source.locations[:3], SPARE))
        with TemporaryDirectory() as folder:
            parent = Path(folder)
            paths = _inputs(parent, source, target, plan)
            file = parent / "migration.json"
            arguments = (
                "migrate-fabric-plan",
                *paths,
                *_BINDING,
                "--format",
                "mapping",
                "-o",
                file,
            )
            success = command(*arguments)
            self.assertEqual(success.returncode, 0, success.stderr)
            original = file.read_text(encoding="utf-8")
            self.assertEqual(
                json.loads(original),
                {"source_to_target": [0, 1, 2, 3], "target_to_source": [0, 1, 2, 3]},
            )
            duplicate = command(*arguments, *_BINDING)
            self.assertEqual(duplicate.returncode, 2, duplicate.stderr)
            self.assertIn("use each device only once", duplicate.stderr)
            self.assertEqual(file.read_text(encoding="utf-8"), original)

    def test_changed_fabric_reports_replacement_and_moves_original_input_buffers(self):
        plan, source, target = spare_fixture()
        inputs = [[11, -4, 37, -26], [], [], []]
        with TemporaryDirectory() as folder:
            paths = _inputs(Path(folder), source, target, plan)
            arguments = ("repair-fabric-plan", *paths)
            missing = command(*arguments)
            self.assertEqual(missing.returncode, 2, missing.stderr)
            self.assertIn("same device locations", missing.stderr)
            details = command(*arguments, *_BINDING, "--format", "details")
            self.assertEqual(details.returncode, 0, details.stderr)
            payload = json.loads(details.stdout)
            self.assertEqual(payload["rank_mapping"], [3, 2, 1, 0])
            self.assertEqual(payload["preserved_rounds"], 1)
            self.assertEqual(payload["first_conflict"]["edge"], [3, 0])
            packed = command(
                *arguments,
                *_BINDING,
                "--format",
                "inputs",
                "--inputs",
                "-",
                "--elements-per-chunk",
                2,
                stdin=json.dumps(inputs),
            )
            self.assertEqual(packed.returncode, 0, packed.stderr)
            self.assertEqual(json.loads(packed.stdout), [[], [], [], inputs[0]])
