import json
import shutil
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from msccl.catalog import _load_catalog, load_runtime_catalog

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
