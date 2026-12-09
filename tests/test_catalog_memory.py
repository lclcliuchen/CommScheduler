import json
import unittest
from dataclasses import FrozenInstanceError
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as XML

from commscheduler import Request, Topology, compile_plan, export_commscheduler_xml
from commscheduler.catalog import (
    CatalogEntry,
    CatalogQuery,
    RuntimeCatalog,
    load_runtime_catalog,
)
from commscheduler.catalog_memory import (
    call_scratch,
    catalog_scratch,
    entry_scratch,
    scratch_document,
)

_EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "runtime-catalog"


def _two_chunks(name, maximum, slots=(1, 1), **fields):
    root = XML.fromstring((_EXAMPLE / "wide.xml").read_bytes())
    root.set("maxBytes", str(maximum))
    for gpu, count in zip(root.findall("gpu"), slots, strict=True):
        gpu.set("s_chunks", str(count))
    raw = XML.tostring(root)
    return CatalogEntry(name, f"{name}.xml", sha256(raw).hexdigest(), raw, **fields)


class EntryScratchTests(unittest.TestCase):
    def test_selection_window_does_not_shrink_registration(self):
        catalog = load_runtime_catalog(_EXAMPLE / "catalog.json")
        wide, basic = map(entry_scratch, catalog.entries)
        self.assertEqual((wide.id, basic.id), ("wide", "basic"))
        self.assertEqual(wide.reserved_bytes, (64, 64))
        self.assertEqual(basic.reserved_bytes, (128, 0))
        self.assertEqual(basic.slots, (1, 0))
        self.assertEqual(basic.ranks, 2)
        self.assertEqual(basic.xml_max_bytes, 128)
        self.assertEqual(basic.selection_max_bytes, 64)
        self.assertEqual(basic.protocol, "Simple")
        self.assertEqual(basic.sha256, catalog.entries[1].sha256)
        with self.assertRaises(FrozenInstanceError):
            basic.slots = (0, 0)

    def test_multiply_then_floor_each_rank_independently(self):
        entry = _two_chunks("odd", 17, (3, 5))
        self.assertEqual(entry_scratch(entry).reserved_bytes, (25, 42))

    def test_maximum_representable_unsigned_product(self):
        maximum = (1 << 64) // 3
        entry = _two_chunks("edge", maximum, (1, 3))
        self.assertEqual(
            entry_scratch(entry).reserved_bytes, (maximum // 2, (1 << 63) - 1)
        )

    def test_intermediate_overflow_is_reported_with_entry_and_rank(self):
        entry = _two_chunks("overflow", (1 << 64) // 3 + 1, (1, 3), max_bytes=128)
        with self.assertRaisesRegex(ValueError, "overflow.*rank 1.*native scratch"):
            entry_scratch(entry)

    def test_entry_requires_a_validated_program(self):
        with self.assertRaisesRegex(TypeError, "catalog entry"):
            entry_scratch({"maxBytes": 32})


class CatalogScratchTests(unittest.TestCase):
    def test_registers_every_priority_but_counts_shared_memory_once(self):
        catalog = load_runtime_catalog(_EXAMPLE / "catalog.json")
        (report,) = catalog_scratch(catalog)
        self.assertEqual(report.ranks, 2)
        self.assertEqual(report.peak_rank_bytes, 128)
        self.assertEqual(report.total_reserved_bytes, 192)
        self.assertEqual(tuple(r.rank for r in report.by_rank), (0, 1))
        self.assertEqual(report.by_rank[0].peak_entries, ("basic",))
        self.assertEqual(report.by_rank[1].peak_entries, ("wide",))

    def test_tied_high_water_entries_have_stable_priority_order(self):
        first = _two_chunks("a", 17, (3, 5), priority=1)
        second = _two_chunks("b", 17, (3, 1), priority=2)
        one = catalog_scratch(RuntimeCatalog((first, second)))
        two = catalog_scratch(RuntimeCatalog((second, first)))
        self.assertEqual(one, two)
        self.assertEqual(one[0].by_rank[0].peak_entries, ("b", "a"))
        self.assertEqual(one[0].by_rank[1].peak_entries, ("a",))
        self.assertEqual(one[0].total_reserved_bytes, 67)

    def test_different_communicator_sizes_remain_independent(self):
        plan = compile_plan(Topology.preset("complete", 3), Request("allgather", 1))
        data = export_commscheduler_xml(plan, max_bytes=16).encode()
        other = CatalogEntry("three", "three.xml", sha256(data).hexdigest(), data)
        two = _two_chunks("two", 17)
        catalog = RuntimeCatalog((other, two))
        reports = catalog_scratch(catalog)
        self.assertEqual([r.ranks for r in reports], [2, 3])
        self.assertEqual(catalog_scratch(catalog, ranks=2), (reports[0],))
        self.assertEqual(catalog_scratch(catalog, ranks=3), (reports[1],))
        self.assertEqual(reports[1].total_reserved_bytes, 0)
        self.assertEqual(reports[1].by_rank[1].peak_entries, ("three",))
        with self.assertRaisesRegex(ValueError, "no programs"):
            catalog_scratch(catalog, ranks=4)

    def test_empty_catalog_and_invalid_filters(self):
        catalog = RuntimeCatalog(())
        self.assertEqual(catalog_scratch(catalog), ())
        with self.assertRaisesRegex(TypeError, "RuntimeCatalog"):
            catalog_scratch([])
        for invalid in (True, 0, 2.0, -3):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                catalog_scratch(catalog, ranks=invalid)


class ScratchLimitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_runtime_catalog(_EXAMPLE / "catalog.json")

    def test_inclusive_cap_and_shortfall_for_every_rank(self):
        for cap, deficits in ((128, (0, 0)), (127, (1, 0)), (0, (128, 64))):
            with self.subTest(cap=cap):
                (report,) = catalog_scratch(self.catalog, max_scratch_bytes=cap)
                self.assertEqual(report.fits, not any(deficits))
                self.assertEqual(
                    tuple(r.excess_bytes for r in report.by_rank), deficits
                )

    def test_effective_limit_is_the_stricter_rank_or_shared_cap(self):
        limits = {0: 256, 1: 60}
        (report,) = catalog_scratch(
            self.catalog, ranks=2, max_scratch_bytes=100, rank_limits=limits
        )
        limits.clear()
        self.assertEqual(tuple(r.limit_bytes for r in report.by_rank), (100, 60))
        self.assertEqual(tuple(r.excess_bytes for r in report.by_rank), (28, 4))
        self.assertFalse(report.fits)

    def test_unlisted_rank_remains_unconstrained_without_a_shared_cap(self):
        (report,) = catalog_scratch(self.catalog, ranks=2, rank_limits={1: 64})
        self.assertTrue(report.fits)
        self.assertIsNone(report.by_rank[0].limit_bytes)
        self.assertEqual(report.by_rank[0].excess_bytes, 0)

    def test_missing_size_unknown_rank_and_unsafe_limit_are_errors(self):
        with self.assertRaisesRegex(ValueError, "explicit"):
            catalog_scratch(self.catalog, rank_limits={0: 0})
        with self.assertRaisesRegex(TypeError, "mapping"):
            catalog_scratch(self.catalog, ranks=2, rank_limits=[128, 64])
        for key in (-1, "1", True, 2):
            with self.subTest(key=key), self.assertRaises(ValueError):
                catalog_scratch(self.catalog, ranks=2, rank_limits={key: 32})
        for bad in (False, -1, 1 << 64, 1.0, "2"):
            with self.subTest(cap=bad), self.assertRaises(ValueError):
                catalog_scratch(self.catalog, max_scratch_bytes=bad)
            with self.subTest(per_rank=bad), self.assertRaises(ValueError):
                catalog_scratch(self.catalog, ranks=2, rank_limits={0: bad})


class DispatchScratchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_runtime_catalog(_EXAMPLE / "catalog.json")

    def test_priority_and_chunk_alignment_use_the_selected_program(self):
        for count, entry, sizes in (
            (4, "basic", (16, 0)),
            (8, "wide", (16, 16)),
            (9, "basic", (36, 0)),
        ):
            with self.subTest(count=count):
                query = CatalogQuery("allreduce", 2, count, 4)
                call = call_scratch(self.catalog, query)
                self.assertEqual(call.entry.id, entry)
                self.assertEqual(call.message_bytes, count * 4)
                self.assertEqual(call.required_bytes, sizes)
                for needed, limit in zip(sizes, call.entry.reserved_bytes, strict=True):
                    self.assertLessEqual(needed, limit)
        self.assertIsNone(
            call_scratch(self.catalog, CatalogQuery("allreduce", 2, 16, 4))
        )

    def test_no_match_differs_from_an_explicit_zero_scratch_call(self):
        plan = compile_plan(Topology.preset("line", 3), Request("allgather", 1))
        raw = export_commscheduler_xml(plan, max_bytes=16).encode()
        catalog = RuntimeCatalog(
            (CatalogEntry("gather", "gather.xml", sha256(raw).hexdigest(), raw),)
        )
        result = call_scratch(catalog, CatalogQuery("allgather", 3, 1, 4))
        self.assertEqual(result.message_bytes, 12)
        self.assertEqual(result.required_bytes, (0, 0, 0))
        self.assertIsNone(call_scratch(catalog, CatalogQuery("allgather", 3, 2, 4)))
        self.assertIsNone(call_scratch(catalog, CatalogQuery("allreduce", 3, 1, 4)))

    def test_call_reuses_dtype_protocol_and_query_checks(self):
        entry = _two_chunks("ints", 64, dtypes=("int32",))
        catalog = RuntimeCatalog((entry,))
        query = CatalogQuery("allreduce", 2, 4, 4, dtype="int32")
        self.assertEqual(call_scratch(catalog, query).required_bytes, (8, 8))
        for settings in (
            {"dtype": "float32"},
            {"dtype": "int32", "protocol": "LL"},
            {},
        ):
            self.assertIsNone(
                call_scratch(catalog, CatalogQuery("allreduce", 2, 4, 4, **settings))
            )
        with self.assertRaisesRegex(TypeError, "RuntimeCatalog"):
            call_scratch((entry,), query)
        with self.assertRaisesRegex(ValueError, "CatalogQuery"):
            call_scratch(catalog, {})


class ScratchDocumentTests(unittest.TestCase):
    def test_json_round_trip_retains_rank_order_and_entry_identity(self):
        catalog = load_runtime_catalog(_EXAMPLE / "catalog.json")
        report = scratch_document(catalog, ranks=2, max_scratch_bytes=65)
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        self.assertEqual(report["format"], "commscheduler.catalog-scratch/v1")
        self.assertFalse(report["fits"])
        (group,) = report["communicators"]
        self.assertEqual(group["total_reserved_bytes"], 192)
        self.assertEqual(group["peak_rank_bytes"], 128)
        self.assertFalse(group["fits"])
        self.assertEqual(group["entries"][1]["sha256"], catalog.entries[1].sha256)
        self.assertEqual(
            group["by_rank"][0],
            {
                "rank": 0,
                "reserved_bytes": 128,
                "limit_bytes": 65,
                "excess_bytes": 63,
                "peak_entries": ["basic"],
            },
        )
        group["entries"][1]["slots"].clear()
        self.assertEqual(entry_scratch(catalog.entries[1]).slots, (1, 0))

    def test_empty_registration_is_explicit(self):
        report = scratch_document(RuntimeCatalog(()))
        self.assertTrue(report["fits"])
        self.assertEqual(report["communicators"], [])
