import json
import shutil
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from msccl.catalog import CatalogEntry, _load_catalog, load_runtime_catalog
from msccl.catalog_compaction import _compact_entry, _manifest_row

_SOURCE = Path(__file__).resolve().parents[1] / "examples" / "runtime-catalog"


class CatalogAssetTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name) / "source"
        shutil.copytree(_SOURCE, self.root)
        self.path = self.root / "catalog.json"

    def test_export_keeps_an_exact_copy_by_entry_id_after_priority_sorting(self):
        original = load_runtime_catalog(self.path)
        documents = {}
        loaded = _load_catalog(self.path, documents=documents)
        self.assertEqual(original, loaded)
        self.assertEqual([e.id for e in loaded.entries], ["wide", "basic"])
        self.assertEqual(set(documents), {"wide", "basic"})
        for entry in loaded.entries:
            (self.root / entry.asset).unlink()
            self.assertEqual(sha256(documents[entry.id]).hexdigest(), entry.sha256)

    def test_same_xml_can_be_installed_at_several_intervals(self):
        data = json.loads(self.path.read_bytes())
        basic = data["entries"][0]
        data["entries"].append(dict(basic, id="second", min_bytes=64, max_bytes=80))
        self.path.write_text(json.dumps(data), encoding="utf-8")
        documents = {}
        catalog = _load_catalog(self.path, documents=documents)
        self.assertEqual(documents["basic"], documents["second"])
        self.assertEqual(len(documents), len(catalog.entries))

    def test_tampered_entry_is_never_retained(self):
        (self.root / "wide.xml").write_bytes(b"<algo/>")
        documents = {}
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            _load_catalog(self.path, documents=documents)
        self.assertNotIn("wide", documents)

    def test_tightening_keeps_instructions_and_is_byte_idempotent(self):
        documents = {}
        catalog = _load_catalog(self.path, documents=documents)
        for entry, expected in zip(catalog.entries, (63, 64), strict=True):
            compact, payload = _compact_entry(entry, documents[entry.id])
            self.assertEqual(compact.max_bytes, expected)
            self.assertEqual(compact.program.stats.max_bytes, expected)
            self.assertEqual(compact.program._actions, entry.program._actions)
            self.assertEqual(compact.program._dependencies, entry.program._dependencies)
            self.assertEqual(compact.priority, entry.priority)
            self.assertEqual(sha256(payload).hexdigest(), compact.sha256)
            self.assertEqual(_compact_entry(compact, payload), (compact, payload))
            self.assertEqual(_manifest_row(compact)["xml"], compact.asset)

    def test_explicit_datatypes_and_permission_survive_tightening(self):
        source = (self.root / "wide.xml").read_bytes()
        entry = CatalogEntry(
            "special",
            "wide.xml",
            sha256(source).hexdigest(),
            source,
            dtypes=("float32", "int32"),
            priority=-2,
            min_bytes=17,
            max_bytes=64,
            allow_input_writes=True,
        )
        compact, _ = _compact_entry(entry, source)
        row = _manifest_row(compact)
        self.assertEqual(row["max_bytes"], 57)
        self.assertEqual(row["min_bytes"], 17)
        self.assertEqual(row["priority"], -2)
        self.assertEqual(row["dtypes"], ["float32", "int32"])
        self.assertTrue(row["allow_input_writes"])

    def test_entry_refuses_another_valid_document(self):
        documents = {}
        wide, basic = _load_catalog(self.path, documents=documents).entries
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            _compact_entry(wide, documents[basic.id])
