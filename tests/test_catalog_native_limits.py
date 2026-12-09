import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as XML

from test_cli import command

from commscheduler import (
    CatalogEntry,
    CatalogQuery,
    Request,
    RuntimeCatalog,
    Topology,
    compile_plan,
    export_commscheduler_xml,
)
from commscheduler.catalog_capacity import message_spans, preserving_max_bytes
from commscheduler.catalog_memory import entry_scratch

_CEILING = 1 << 31


def _document(collective, chunks=1):
    graph = Topology.preset("complete", 2)
    return export_commscheduler_xml(
        compile_plan(graph, Request(collective, chunks)), max_bytes=1 << 35
    ).encode()


def _entry(name, document, **options):
    return CatalogEntry(
        name, f"{name}.xml", sha256(document).hexdigest(), document, **options
    )


class NativeCatalogLimitTests(unittest.TestCase):
    def test_specialized_alltoall_name_has_distinct_native_dispatch(self):
        tree = XML.fromstring(_document("alltoall"))
        tree.set("name", "2D")
        with self.assertRaisesRegex(
            ValueError, "native 2D AllToAll bypasses the catalog XML"
        ):
            _entry("reserved", XML.tostring(tree))
        for name in ("2d", "2D-ring"):
            tree.set("name", name)
            ordinary = _entry("ordinary", XML.tostring(tree))
            self.assertIs(
                RuntimeCatalog((ordinary,)).select(CatalogQuery("alltoall", 2, 1, 4)),
                ordinary,
            )

    def test_gather_aligns_below_its_byte_count_and_rejects_the_first_overflow(self):
        entry = _entry("gather", _document("allgather"), dtypes=("int32",))
        catalog = RuntimeCatalog((entry,))
        query = CatalogQuery("allgather", 2, (_CEILING // 8) - 1, 4, dtype="int32")
        allowed = catalog.select(query)
        self.assertIs(allowed, entry)
        denied = CatalogQuery("allgather", 2, _CEILING // 8, 4, dtype="int32")
        self.assertIsNone(catalog.select(denied))
        self.assertEqual(
            catalog.inspect(denied)[0].reasons,
            ("total call bytes exceed the selector's signed integer range",),
        )
        span = message_spans(entry)[0]
        self.assertEqual((span.last_bytes, span.stride_bytes), (_CEILING - 8, 8))
        self.assertEqual(preserving_max_bytes(entry), _CEILING - 7)
        self.assertEqual(entry_scratch(entry).selection_max_bytes, _CEILING)

    def test_reduce_element_limits_use_width_and_direct_alltoall_accepts_more_elements(
        self,
    ):
        for name, ranks_per_count in (
            ("allreduce", 1),
            ("reduce-scatter", 2),
            ("alltoall", 2),
        ):
            with self.subTest(collective=name):
                entry = _entry("native", _document(name))
                catalog = RuntimeCatalog((entry,))
                over = CatalogQuery(name, 2, _CEILING // ranks_per_count, 8)
                under = CatalogQuery(name, 2, over.count - 1, 8)
                self.assertIs(catalog.select(under), entry)
                if name == "alltoall":
                    self.assertIs(catalog.select(over), entry)
                    self.assertGreater(
                        message_spans(entry)[-1].last_bytes, _CEILING * 8
                    )
                else:
                    self.assertIsNone(catalog.select(over))
                    self.assertIn(
                        "elements exceed", catalog.inspect(over)[0].reasons[0]
                    )
                    self.assertEqual(
                        message_spans(entry)[-1].last_bytes, under.message_bytes
                    )

    def test_high_window_requires_only_one_width_for_untyped_entries(self):
        document = _document("allreduce")
        minimum, maximum = _CEILING + 4, _CEILING + 24
        entry = _entry("first", document, min_bytes=minimum, max_bytes=maximum)
        self.assertEqual(
            tuple(span.element_bytes for span in message_spans(entry)), (2, 4, 8)
        )
        second = _entry("second", document, min_bytes=minimum + 2, max_bytes=maximum)
        with self.assertRaisesRegex(
            ValueError, f"overlap at {minimum + 2} bytes with equal priority"
        ):
            RuntimeCatalog((entry, second))
        with self.assertRaisesRegex(ValueError, "unreachable byte window for int8"):
            _entry(
                "byte", document, min_bytes=minimum, max_bytes=maximum, dtypes=("int8",)
            )
        wide = _entry(
            "wide", document, min_bytes=minimum, max_bytes=maximum, dtypes=("float64",)
        )
        self.assertEqual(entry_scratch(wide).selection_max_bytes, maximum)

    def test_selector_clips_a_large_catalog_without_materializing_messages(self):
        document = _document("allgather")
        with TemporaryDirectory() as folder:
            destination = Path(folder)
            asset = destination / "gather.xml"
            asset.write_bytes(document)
            manifest = destination / "catalog.json"
            manifest.write_text(
                json.dumps(
                    {
                        "format": "commscheduler.runtime-catalog/v2",
                        "entries": [
                            {
                                "id": "gather",
                                "xml": asset.name,
                                "sha256": sha256(document).hexdigest(),
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            args = (
                "select-runtime",
                manifest,
                "allgather",
                "--ranks",
                2,
                "--dtype",
                "float64",
                "--count",
            )
            result = command(*args, _CEILING // 16 - 1)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["selected"]["id"], "gather")
            rejected = command(*args, _CEILING // 16)
            self.assertEqual(rejected.returncode, 0, rejected.stderr)
            report = json.loads(rejected.stdout)
            self.assertIsNone(report["selected"])
            self.assertEqual(
                (report["selection_count"], report["selection_unit"]),
                (_CEILING, "bytes"),
            )
            self.assertIn("signed integer range", report["matches"][0]["reasons"][0])
