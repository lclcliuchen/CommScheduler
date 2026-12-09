"""Exercise the same runtime calls before and after catalog compaction."""

import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from commscheduler import (
    CatalogQuery,
    CustomRequest,
    Request,
    Slot,
    Topology,
    compile_plan,
    export_commscheduler_xml,
    load_runtime_catalog,
    replay_runtime_message,
)
from commscheduler.catalog import CATALOG_FORMAT
from commscheduler.catalog_compaction import write_compact_catalog
from commscheduler.io import custom_collective_document


class CatalogCompactionReplayTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.catalog = self.root / "catalog.json"
        self.rows = []

    def add(self, name, request, ranks=2, protocol="Simple", **options):
        plan = compile_plan(Topology.preset("complete", ranks), request)
        xml = export_commscheduler_xml(plan, max_bytes=4096, protocol=protocol).encode()
        file = self.root / f"{name}.xml"
        file.write_bytes(xml)
        row = {
            "id": name,
            "xml": file.name,
            "sha256": sha256(xml).hexdigest(),
            "max_bytes": 113,
            **options,
        }
        if isinstance(request, CustomRequest):
            row["request"] = custom_collective_document(request)
        self.rows.append(row)

    def pair(self, **opts):
        self.catalog.write_text(
            json.dumps({"format": CATALOG_FORMAT, "entries": self.rows}),
            encoding="utf-8",
        )
        before = load_runtime_catalog(self.catalog)
        after = load_runtime_catalog(
            write_compact_catalog(self.catalog, self.root / "out", **opts)
        )
        return before, after

    def test_typed_programs_keep_arithmetic_and_sources_across_protocols(self):
        for protocol, dtype in (
            ("LL", "float16"),
            ("LL128", "bfloat16"),
            ("Simple", "float32"),
        ):
            self.add(dtype, Request("allreduce", 2), protocol=protocol, dtypes=[dtype])
        before, after = self.pair()
        for dtype, width in (("float16", 2), ("bfloat16", 2), ("float32", 4)):
            for count in range(2, 113 // width + 1, 2):
                call = CatalogQuery("allreduce", 2, count, width, dtype=dtype)
                values = ((1 + 2.0**-8,) * count, (0.0,) * count)
                result = replay_runtime_message(after, call, values)
                self.assertEqual(result, replay_runtime_message(before, call, values))
                self.assertEqual(result.catalog_id, dtype)
                self.assertEqual(
                    result.values[0][0], 1 if dtype == "bfloat16" else 1 + 2.0**-8
                )

    def test_custom_exchange_receives_the_same_indexed_scalars(self):
        swap = CustomRequest((1, 1), (((Slot(1, 0),),), ((Slot(0, 0),),)))
        self.add("exchange", swap, max_bytes=20)
        before, after = self.pair()
        query = CatalogQuery("custom", 2, 4, 4, request=swap)
        values = ((1, 2, 3, 4), (6, 7, 8, 9))
        output = replay_runtime_message(after, query, values)
        self.assertEqual(output, replay_runtime_message(before, query, values))
        self.assertEqual(output.values, tuple(reversed(values)))

    def test_rank_limit_for_mixed_sizes_fails_before_writing(self):
        self.add("two", Request("allreduce", 1))
        self.add("three", Request("allreduce", 2), ranks=3)
        with self.assertRaisesRegex(ValueError, "one communicator size"):
            self.pair(rank_limits={0: 100})
        self.assertFalse((self.root / "out").exists())
        before, after = self.pair(max_scratch_bytes=4096)
        self.assertEqual([e.id for e in before.entries], [e.id for e in after.entries])
