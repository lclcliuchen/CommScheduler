import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from commscheduler.catalog import load_runtime_catalog
from commscheduler.catalog_compaction import write_compact_catalog
from commscheduler.catalog_memory import catalog_scratch

_CATALOG = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "runtime-catalog"
    / "catalog.json"
)


class CompactDirectoryTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.output = Path(folder.name) / "deployment"

    def test_output_is_standalone_and_reopens_under_tighter_limits(self):
        ready = write_compact_catalog(
            _CATALOG, self.output, max_scratch_bytes=64, rank_limits={1: 31}
        )
        self.assertEqual(ready, self.output / "catalog.json")
        catalog = load_runtime_catalog(ready)
        self.assertEqual(
            {p.name for p in self.output.iterdir()},
            {"catalog.json", *(e.asset for e in catalog.entries)},
        )
        self.assertEqual(catalog_scratch(catalog)[0].total_reserved_bytes, 95)
        original = {p.name: p.read_bytes() for p in self.output.iterdir()}
        with self.assertRaises(FileExistsError):
            write_compact_catalog(_CATALOG, self.output)
        self.assertEqual(
            {p.name: p.read_bytes() for p in self.output.iterdir()}, original
        )

    def test_budget_failure_precedes_directory_creation(self):
        with self.assertRaisesRegex(ValueError, "rank 1"):
            write_compact_catalog(_CATALOG, self.output, rank_limits={1: 30})
        self.assertFalse(self.output.exists())

    def test_replacement_asset_survives_cleanup(self):
        def fail(target, pending):
            xml = next(self.output.glob("*.xml"))
            replacement = self.output / "replacement"
            replacement.write_bytes(b"other file")
            replacement.replace(xml)
            raise OSError("unavailable")

        with patch.object(Path, "hardlink_to", fail):
            with self.assertRaisesRegex(OSError, "unavailable"):
                write_compact_catalog(_CATALOG, self.output)
        (remaining,) = self.output.iterdir()
        self.assertEqual(remaining.read_bytes(), b"other file")

    def test_failure_at_publication_cleans_created_files(self):
        with patch.object(Path, "hardlink_to", side_effect=OSError("publish denied")):
            with self.assertRaisesRegex(OSError, "publish denied"):
                write_compact_catalog(_CATALOG, self.output)
        self.assertFalse(self.output.exists())

    def test_late_manifest_collision_does_not_replace_or_remove_other_files(self):
        publish = Path.hardlink_to

        def late_collision(target, pending):
            self.assertTrue(pending.is_file())
            self.assertEqual(len(list(self.output.glob("*.xml"))), 2)
            target.write_bytes(b"reserved by another writer")
            publish(target, pending)

        with patch.object(Path, "hardlink_to", late_collision):
            with self.assertRaises(FileExistsError):
                write_compact_catalog(_CATALOG, self.output)
        ready = self.output / "catalog.json"
        self.assertEqual(list(self.output.iterdir()), [ready])
        self.assertEqual(ready.read_bytes(), b"reserved by another writer")

    def test_interrupt_during_second_xml_write_removes_only_partial_output(self):
        original = Path.open
        seen = []

        def interrupt(path, *args, **kwargs):
            if path.suffix == ".xml" and args and args[0] == "xb":
                seen.append(path)
                if len(seen) == 2:
                    raise KeyboardInterrupt
            return original(path, *args, **kwargs)

        with patch.object(Path, "open", interrupt):
            with self.assertRaises(KeyboardInterrupt):
                write_compact_catalog(_CATALOG, self.output)
        self.assertFalse(self.output.exists())
