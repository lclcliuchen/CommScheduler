import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from test_catalog_migration import _line_fabrics
from test_cli import command
from test_runtime_batch_migration import _line_exchange

from commscheduler import composed_fabric_document, load_runtime_catalog
from commscheduler.catalog import CATALOG_FORMAT


class CatalogMigrationCLITests(unittest.TestCase):
    def test_publishes_relocated_assets_and_reports_the_new_dispatch_digest(self):
        source, target = _line_fabrics()
        with TemporaryDirectory() as folder:
            root = Path(folder)
            asset = root / "exchange.xml"
            document = _line_exchange().encode()
            asset.write_bytes(document)
            catalog = root / "original.json"
            catalog.write_text(
                json.dumps(
                    {
                        "format": CATALOG_FORMAT,
                        "entries": [
                            {
                                "id": "exchange",
                                "xml": asset.name,
                                "sha256": sha256(document).hexdigest(),
                                "dtypes": ["int32"],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            original_catalog = catalog.read_bytes()
            source_file = root / "source.json"
            source_file.write_text(
                json.dumps(composed_fabric_document(source)), encoding="utf-8"
            )
            target_json = json.dumps(composed_fabric_document(target))
            destination = root / "deployment"
            args = ("relocate-catalog", catalog, source_file, "-", destination)
            failure = command(*args, stdin=target_json)
            self.assertEqual(failure.returncode, 2, failure.stderr)
            self.assertIn("catalog entry 'exchange'", failure.stderr)
            self.assertFalse(destination.exists())

            result = command(*args, "--split-crossings", stdin=target_json)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["format"], "commscheduler.runtime-catalog-migration/v1")
            self.assertEqual(report["source_to_target"], [1, 2, 3, 0])
            self.assertEqual(report["target_to_source"], [3, 0, 1, 2])
            registered = destination / "catalog.json"
            self.assertEqual(Path(report["catalog"]), registered)
            (entry,) = load_runtime_catalog(registered).entries
            self.assertEqual(
                report["entries"],
                {"exchange": {"sha256": entry.sha256, "split_instructions": 2}},
            )
            self.assertEqual(catalog.read_bytes(), original_catalog)
            self.assertEqual(asset.read_bytes(), document)
            chosen = command(
                "select-runtime",
                registered,
                "alltoall",
                "--ranks",
                4,
                "--count",
                2,
                "--dtype",
                "int32",
            )
            self.assertEqual(chosen.returncode, 0, chosen.stderr)
            self.assertEqual(
                json.loads(chosen.stdout)["selected"]["sha256"], entry.sha256
            )

    def test_rejects_competing_stdin_inputs_and_batch_modes_before_writing(self):
        duplicate = command("relocate-catalog", "unused.json", "-", "-", "unused")
        self.assertEqual(duplicate.returncode, 2)
        self.assertIn("only one fabric", duplicate.stderr)
        conflict = command(
            "relocate-catalog",
            "unused.json",
            "source.json",
            "target.json",
            "unused",
            "--split-batches",
            "--split-crossings",
        )
        self.assertEqual(conflict.returncode, 2)
        self.assertIn("not allowed with argument", conflict.stderr)
