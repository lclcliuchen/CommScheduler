import json
import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from commscheduler import (
    CatalogQuery,
    CustomRequest,
    FabricHost,
    FabricLink,
    RankLocation,
    Request,
    Slot,
    Topology,
    compile_plan,
    compose_fabric,
    export_commscheduler_xml,
    load_runtime_catalog,
    replay_runtime_message,
    select_fabric_devices,
)
from commscheduler.catalog import CATALOG_FORMAT
from commscheduler.catalog_capacity import message_spans
from commscheduler.catalog_migration import migrate_fabric_catalog
from commscheduler.io import custom_collective_document


def _line_fabrics():
    local = Topology.preset("line", 2, capacity=3)
    hosts = (
        FabricHost("edge-a", local, ("GPU0", "GPU1"), "GPU1"),
        FabricHost("edge-b", local, ("GPU2", "GPU3"), "GPU2"),
    )
    first = RankLocation("edge-a", "GPU1")
    second = RankLocation("edge-b", "GPU2")
    source = compose_fabric(
        hosts, (FabricLink(first, second, 3, 5), FabricLink(second, first, 3, 9))
    )
    target = select_fabric_devices(
        source, source.locations[-1:] + source.locations[:-1]
    )
    return source, target


class CatalogMigrationTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root / "catalog.json"
        self.output = self.root / "moved"
        self.rows = []

    def add(self, name, document, **options):
        xml = self.root / f"{name}.xml"
        xml.write_bytes(document)
        self.rows.append(
            {
                "id": name,
                "xml": xml.name,
                "sha256": sha256(document).hexdigest(),
                **options,
            }
        )
        self.path.write_text(
            json.dumps({"format": CATALOG_FORMAT, "entries": self.rows}),
            encoding="utf-8",
        )
        return xml

    def test_moves_batched_assets_and_preserves_typed_selection(self):
        source, target = _line_fabrics()
        plan = compile_plan(source.topology, Request("alltoall", 1))
        document = export_commscheduler_xml(
            plan, max_bytes=128, protocol="LL128", batch=True
        ).encode()
        original = self.add(
            "base", document, min_bytes=16, max_bytes=65, dtypes=["int32", "float32"]
        )
        self.add(
            "preferred",
            document,
            min_bytes=32,
            max_bytes=97,
            dtypes=["int32"],
            priority=1,
        )
        with self.assertRaisesRegex(
            ValueError, "catalog entry 'preferred'.*spans reordered peer segments"
        ):
            migrate_fabric_catalog(self.path, source, target)
        migration = migrate_fabric_catalog(
            self.path, source, target, split_crossings=True
        )
        self.assertFalse(self.output.exists())
        self.assertEqual(migration.source_to_target, (1, 2, 3, 0))
        self.assertEqual(migration.target_to_source, (3, 0, 1, 2))
        self.assertEqual(tuple(migration.programs), ("preferred", "base"))
        self.assertEqual(migration.programs["base"].split_instructions, 2)
        after = load_runtime_catalog(migration.write(self.output))
        before = load_runtime_catalog(self.path)
        self.assertEqual(len(list(self.output.glob("*.xml"))), 1)
        self.assertEqual(original.read_bytes(), document)
        for old, moved in zip(before.entries, after.entries, strict=True):
            self.assertEqual(old.id, moved.id)
            self.assertNotEqual(old.sha256, moved.sha256)
            self.assertEqual(message_spans(old), message_spans(moved))
            self.assertEqual(old.priority, moved.priority)
            self.assertEqual(old.dtypes, moved.dtypes)
            self.assertEqual(old.min_bytes, moved.min_bytes)
            self.assertEqual(old.max_bytes, moved.max_bytes)
        for dtype, width, selected in (
            ("int32", 1, "base"),
            ("int32", 2, "preferred"),
            ("float32", 2, "base"),
        ):
            with self.subTest(dtype=dtype, width=width):
                query = CatalogQuery(
                    "alltoall", 4, width, 4, dtype=dtype, topology=source.topology
                )
                moved_query = migration.remap_query(query)
                self.assertEqual(moved_query.topology, target.topology)
                self.assertEqual(before.inspect(query), after.inspect(moved_query))
                self.assertEqual(after.select(moved_query).id, selected)
                values = tuple(
                    tuple(rank * 100 + i for i in range(4 * width)) for rank in range(4)
                )
                adapter = migration.programs[selected]
                result = adapter.restore_replay(
                    replay_runtime_message(
                        after,
                        moved_query,
                        adapter.pack_inputs(values, elements_per_chunk=width),
                    )
                )
                expected = replay_runtime_message(before, query, values)
                self.assertEqual(
                    (result.values, result.origins), (expected.values, expected.origins)
                )
        restricted = replace(
            source.topology,
            links=tuple(
                link
                for link in source.topology.links
                if (link.source, link.target) != (1, 2)
            ),
        )
        call = CatalogQuery("alltoall", 4, 2, 4, dtype="int32", topology=restricted)
        self.assertIsNone(before.select(call))
        mapped = migration.remap_query(call)
        self.assertIsNone(after.select(mapped))
        self.assertIn("2->3", after.inspect(mapped)[0].reasons[0])
        with self.assertRaisesRegex(ValueError, "query rank count"):
            migration.remap_query(CatalogQuery("allgather", 2, 1, 4))
        with self.assertRaisesRegex(TypeError, "requires a CatalogQuery"):
            migration.remap_query(call.collective)

    def test_moves_custom_provenance_and_formal_write_permission(self):
        examples = Path(__file__).resolve().parents[1] / "examples"
        document = (examples / "mutable-custom-sum.xml").read_bytes()
        contract = CustomRequest((1, 1), ((), ((Slot(0, 0), Slot(1, 0)),)))
        self.add(
            "owned-sum",
            document,
            request=custom_collective_document(contract),
            allow_input_writes=True,
        )
        source = compose_fabric(
            (FabricHost("host", Topology.preset("line", 2), ("GPU0", "GPU1"), "GPU0"),)
        )
        target = select_fabric_devices(source, source.locations[::-1])
        migration = migrate_fabric_catalog(self.path, source, target)
        after = load_runtime_catalog(migration.write(self.output))
        (entry,) = after.entries
        self.assertTrue(entry.allow_input_writes)
        self.assertEqual(
            entry.request, CustomRequest((1, 1), (contract.output_sources[1], ()))
        )
        denied = migration.remap_query(
            CatalogQuery("custom", 2, 1, 4, request=contract)
        )
        self.assertEqual(denied.request, entry.request)
        self.assertIsNone(after.select(denied))
        allowed = replace(denied, allow_input_writes=True)
        adapter = migration.programs["owned-sum"]
        result = adapter.restore_replay(
            replay_runtime_message(after, allowed, adapter.pack_inputs(((17,), (-9,))))
        )
        self.assertEqual(result.values, ((), (8,)))
        self.assertEqual(result.origins, ((), ((Slot(0, 0), Slot(1, 0)),)))

    def test_late_bad_program_never_creates_the_output_directory(self):
        source, target = _line_fabrics()
        self.add(
            "accepted",
            export_commscheduler_xml(
                compile_plan(source.topology, Request("allgather", 1)), batch=False
            ).encode(),
            priority=1,
        )
        bad = self.add(
            "missing-links",
            export_commscheduler_xml(
                compile_plan(Topology.preset("complete", 4), Request("alltoall", 1)),
                batch=False,
            ).encode(),
        )
        with self.assertRaisesRegex(
            ValueError,
            "catalog entry 'missing-links'.*links absent from the source fabric",
        ):
            migrate_fabric_catalog(self.path, source, target).write(self.output)
        self.assertFalse(self.output.exists())
        bad.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "digest mismatch for 'missing-links'"):
            migrate_fabric_catalog(self.path, source, target).write(self.output)
        self.assertFalse(self.output.exists())

    def test_write_failure_does_not_publish_a_partial_catalog(self):
        source, target = _line_fabrics()
        self.add(
            "exchange",
            export_commscheduler_xml(
                compile_plan(source.topology, Request("allgather", 1)), batch=False
            ).encode(),
        )
        migration = migrate_fabric_catalog(self.path, source, target)
        with (
            patch.object(Path, "hardlink_to", side_effect=OSError("unavailable")),
            self.assertRaisesRegex(OSError, "unavailable"),
        ):
            migration.write(self.output)
        self.assertFalse(self.output.exists())
        ready = migration.write(self.output)
        original = ready.read_bytes()
        with self.assertRaises(FileExistsError):
            migration.write(self.output)
        self.assertEqual(ready.read_bytes(), original)
