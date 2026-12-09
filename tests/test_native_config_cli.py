import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as XML

from test_cli import command

from commscheduler import load_runtime_catalog

_CATALOG = Path(__file__).resolve().parents[1] / "examples/runtime-catalog/catalog.json"


class NativeConfigCLITests(unittest.TestCase):
    def test_export_reports_ordered_native_registrations(self):
        with TemporaryDirectory() as folder:
            destination = Path(folder) / "native files"
            exported = command("export-native-config", _CATALOG, destination)
            self.assertEqual(exported.returncode, 0, exported.stderr)
            report = json.loads(exported.stdout)
            self.assertEqual(report["format"], "commscheduler.native-config/v1")
            path = Path(report["config"])
            self.assertEqual(path, destination.resolve() / "commscheduler-config.xml")
            self.assertEqual(
                [entry["id"] for entry in report["registrations"]], ["wide", "basic"]
            )
            original = load_runtime_catalog(_CATALOG)
            self.assertEqual(len(list(destination.iterdir())), 3)
            for entry, native, matched in zip(
                original.entries,
                XML.parse(path).getroot(),
                report["registrations"],
                strict=True,
            ):
                asset = Path(native.get("path"))
                self.assertEqual(matched["asset"], asset.name)
                self.assertEqual(
                    matched["sha256"], sha256(asset.read_bytes()).hexdigest()
                )
                self.assertEqual(matched["sha256"], entry.sha256)
                self.assertEqual(matched["protocol"], native.get("proto"))
                self.assertEqual(
                    matched["scratch_bytes"],
                    [
                        slot
                        * entry.program.stats.max_bytes
                        // entry.program.stats.chunks_per_loop
                        for slot in entry.program.stats.scratch_chunks
                    ],
                )
            verified = command("verify-native-config", _CATALOG, path)
            self.assertEqual(verified.returncode, 0, verified.stderr)
            self.assertEqual(json.loads(verified.stdout), report)
            asset.write_bytes(b"unsealed asset")
            failed = command("verify-native-config", _CATALOG, path)
            self.assertEqual(failed.returncode, 2)
            self.assertIn("differs from its catalog digest", failed.stderr)

    def test_refuses_to_replace_an_existing_directory(self):
        with TemporaryDirectory() as folder:
            destination = Path(folder)
            unrelated = destination / "keep.xml"
            unrelated.write_bytes(b"previous artifact")
            exported = command("export-native-config", _CATALOG, destination)
            self.assertEqual(exported.returncode, 2)
            self.assertIn("File exists", exported.stderr)
            self.assertEqual(tuple(destination.iterdir()), (unrelated,))
            self.assertEqual(unrelated.read_bytes(), b"previous artifact")
