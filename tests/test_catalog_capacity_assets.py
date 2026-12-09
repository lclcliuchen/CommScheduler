import json
import shutil
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from commscheduler.catalog import (
    CatalogEntry,
    CatalogQuery,
    _load_catalog,
    load_runtime_catalog,
)
from commscheduler.catalog_compaction import (
    _compact_entry,
    _manifest_row,
    export_compact_catalog,
)
from commscheduler.catalog_memory import catalog_scratch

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

    def install(self, manifest, assets):
        output = self.root.parent / "smaller"
        output.mkdir()
        path = output / "catalog.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        for filename, payload in assets.items():
            self.assertEqual(filename, f"program-{sha256(payload).hexdigest()}.xml")
            (output / filename).write_bytes(payload)
        return path

    def test_compact_export_preserves_all_routing_decisions(self):
        original = load_runtime_catalog(self.path)
        manifest, assets = export_compact_catalog(
            self.path, max_scratch_bytes=64, rank_limits={1: 31}
        )
        path = self.install(manifest, assets)
        compact = load_runtime_catalog(path)
        (group,) = catalog_scratch(compact)
        self.assertEqual(group.total_reserved_bytes, 95)
        self.assertEqual(export_compact_catalog(path), (manifest, assets))
        for width in (1, 2, 4, 8):
            for count in range(1, 130):
                call = CatalogQuery("allreduce", 2, count, width)
                before = original.select(call)
                after = compact.select(call)
                self.assertEqual(
                    getattr(before, "id", None), getattr(after, "id", None)
                )
                self.assertEqual(
                    [m.compatible for m in original.inspect(call)],
                    [m.compatible for m in compact.inspect(call)],
                )

    def test_budget_failure_retains_the_original(self):
        before = {p.name: p.read_bytes() for p in self.root.iterdir() if p.is_file()}
        for opts, error in [
            ({"rank_limits": {1: 30}}, "rank 1 needs 31"),
            ({"max_scratch_bytes": 63}, "rank 0 needs 64"),
            ({"rank_limits": {2: 500}}, "outside"),
        ]:
            with self.assertRaisesRegex(ValueError, error):
                export_compact_catalog(self.path, **opts)
        self.assertEqual(
            before, {p.name: p.read_bytes() for p in self.root.iterdir() if p.is_file()}
        )

    def test_shared_asset_can_split_when_catalog_windows_differ(self):
        data = json.loads(self.path.read_bytes())
        basic = data["entries"][0]
        data["entries"].append(dict(basic, id="large", min_bytes=64, max_bytes=80))
        self.path.write_text(json.dumps(data), encoding="utf-8")
        manifest, assets = export_compact_catalog(self.path)
        self.assertEqual(len(assets), 3)
        entries = {
            e.id: e
            for e in load_runtime_catalog(self.install(manifest, assets)).entries
        }
        self.assertEqual(entries["basic"].program.stats.max_bytes, 64)
        self.assertEqual(entries["large"].program.stats.max_bytes, 80)
