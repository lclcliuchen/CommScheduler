import json
import unittest
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as XML

from commscheduler.catalog import (
    CatalogEntry,
    CatalogQuery,
    RuntimeCatalog,
    load_runtime_catalog,
)
from commscheduler.catalog_capacity import (
    capacity_document,
    entry_capacity,
    message_spans,
    preserving_max_bytes,
)

_EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "runtime-catalog"


def _entry(*, maximum=128, slots=(1, 1), **options):
    root = XML.fromstring((_EXAMPLE / "wide.xml").read_bytes())
    root.set("maxBytes", str(maximum))
    for gpu, amount in zip(root.findall("gpu"), slots, strict=True):
        gpu.set("s_chunks", str(amount))
    xml = XML.tostring(root)
    return CatalogEntry("pair", "pair.xml", sha256(xml).hexdigest(), xml, **options)


class MessageSpanTests(unittest.TestCase):
    def test_alignment_reduces_only_the_two_chunk_upper_bound(self):
        wide, basic = load_runtime_catalog(_EXAMPLE / "catalog.json").entries
        self.assertEqual(preserving_max_bytes(wide), 63)
        self.assertEqual(preserving_max_bytes(basic), 64)
        self.assertEqual([s.last_bytes for s in message_spans(wide)], [62, 60, 56, 48])
        self.assertEqual([s.last_bytes for s in message_spans(basic)], [63, 62, 60, 56])

    def test_named_types_keep_separate_contracts_and_aligned_steps(self):
        entry = _entry(
            min_bytes=17, max_bytes=63, dtypes=("float32", "int32", "float64")
        )
        catalog = RuntimeCatalog((entry,))
        spans = message_spans(entry)
        self.assertEqual(tuple(s.dtype for s in spans), entry.dtypes)
        self.assertEqual(preserving_max_bytes(entry), 57)
        for span in spans:
            calls = (
                CatalogQuery(
                    "allreduce", 2, count, span.element_bytes, dtype=span.dtype
                )
                for count in range(1, 67)
            )
            expected = [q.message_bytes for q in calls if catalog.select(q) is entry]
            self.assertEqual(list(span.sizes), expected)

    def test_unreachable_widths_do_not_inflate_singleton(self):
        entry = _entry(min_bytes=18, max_bytes=20)
        (span,) = message_spans(entry)
        self.assertIsNone(span.dtype)
        self.assertEqual(span.element_bytes, 1)
        self.assertEqual(list(span.sizes), [18])
        self.assertEqual(preserving_max_bytes(entry), 19)

    def test_no_materialization_of_large_message_ranges(self):
        entry = _entry(maximum=(1 << 63) - 1)
        spans = message_spans(entry)
        for span in spans:
            self.assertEqual(
                span.sizes, entry.compatible_message_bytes(span.element_bytes)
            )
            self.assertLess(span.last_bytes, entry.program.stats.supported_max_bytes)
        self.assertGreater(len(spans[0].sizes), 1_000_000)

    def test_requires_valid_catalog_entry(self):
        with self.assertRaisesRegex(TypeError, "catalog entry"):
            message_spans(b"xml")


class EntryCapacityTests(unittest.TestCase):
    def test_one_extra_byte_of_xml_bound_requires_no_extra_byte_of_scratch(self):
        selected = entry_capacity(_entry(max_bytes=64), max_scratch_bytes=31)
        self.assertEqual(selected.safe_max_bytes, 63)
        self.assertTrue(selected.fits)
        self.assertFalse(selected.blocking_ranks)
        for row in selected.by_rank:
            self.assertEqual(row.current_reserved_bytes, 64)
            self.assertEqual(row.preserving_reserved_bytes, 31)
        short = entry_capacity(_entry(max_bytes=64), max_scratch_bytes=30)
        self.assertFalse(short.fits)
        self.assertEqual(short.blocking_ranks, (0, 1))

    def test_inverse_matches_exhaustive_native_reservations(self):
        for count in (1, 2, 3, 5, 19):
            entry = _entry(slots=(1, count), max_bytes=82)
            feasible = [(n, n * count // 2) for n in range(129)]
            for cap in range(131):
                row = entry_capacity(entry, rank_limits={1: cap}).by_rank[1]
                self.assertEqual(
                    row.safe_max_bytes, max(n for n, price in feasible if price <= cap)
                )
                self.assertEqual(row.limit_bytes, cap)

    def test_tight_rank_restrictions_and_zero_slots(self):
        _, basic = load_runtime_catalog(_EXAMPLE / "catalog.json").entries
        result = entry_capacity(basic, max_scratch_bytes=64, rank_limits={0: 68, 1: 0})
        self.assertEqual(result.safe_max_bytes, 64)
        self.assertEqual(result.by_rank[0].limit_bytes, 64)
        self.assertEqual(result.by_rank[1].safe_max_bytes, 128)
        self.assertTrue(result.fits)
        too_small = entry_capacity(basic, max_scratch_bytes=64, rank_limits={0: 63})
        self.assertEqual(too_small.blocking_ranks, (0,))

    def test_overflowing_product_can_be_repaired_by_tightening(self):
        enormous = _entry(maximum=(1 << 63) - 1, slots=(1, 3), max_bytes=96)
        advice = entry_capacity(enormous, max_scratch_bytes=(1 << 64) - 1)
        self.assertEqual(advice.safe_max_bytes, ((1 << 64) - 1) // 3)
        self.assertIsNone(advice.by_rank[1].current_reserved_bytes)
        self.assertEqual(advice.by_rank[1].preserving_reserved_bytes, 142)
        self.assertTrue(advice.fits)

    def test_invalid_limits_cannot_change_the_solution(self):
        entry = _entry()
        for cap in (True, -1, 2.0, 1 << 64):
            with self.assertRaisesRegex(ValueError, "unsigned"):
                entry_capacity(entry, max_scratch_bytes=cap)
            with self.assertRaisesRegex(ValueError, "unsigned"):
                entry_capacity(entry, rank_limits={0: cap})
        with self.assertRaisesRegex(ValueError, "outside"):
            entry_capacity(entry, rank_limits={2: 12})


class CapacityDocumentTests(unittest.TestCase):
    def setUp(self):
        self.catalog = load_runtime_catalog(_EXAMPLE / "catalog.json")

    def test_rank_peaks_capture_shared_allocations(self):
        report = capacity_document(
            self.catalog, ranks=2, max_scratch_bytes=64, rank_limits={1: 31}
        )
        self.assertEqual(report["format"], "commscheduler.catalog-capacity/v1")
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        self.assertTrue(report["fits"])
        (group,) = report["communicators"]
        self.assertEqual(group["current_bytes"], [128, 64])
        self.assertEqual(group["preserving_bytes"], [64, 31])
        self.assertEqual(group["saved_bytes"], [64, 33])
        self.assertEqual([e["id"] for e in group["entries"]], ["wide", "basic"])

    def test_reports_every_impossible_entry(self):
        report = capacity_document(self.catalog, max_scratch_bytes=30)
        self.assertFalse(report["fits"])
        (group,) = report["communicators"]
        self.assertFalse(group["fits"])
        self.assertEqual([e["blocking_ranks"] for e in group["entries"]], [[0, 1], [0]])
        self.assertEqual(group["preserving_bytes"], [64, 31])

    def test_overflow_is_not_counted_as_zero_savings(self):
        entry = _entry(maximum=(1 << 63) - 1, slots=(1, 3), max_bytes=96)
        report = capacity_document(RuntimeCatalog((entry,)))
        (group,) = report["communicators"]
        self.assertIsNone(group["current_bytes"][1])
        self.assertIsNone(group["saved_bytes"][1])
        self.assertEqual(group["preserving_bytes"], [47, 142])
        self.assertTrue(group["fits"])

    def test_catalog_scope_and_empty_contract(self):
        self.assertEqual(capacity_document(RuntimeCatalog(()))["communicators"], [])
        with self.assertRaisesRegex(ValueError, "explicit"):
            capacity_document(self.catalog, rank_limits={1: 30})
        with self.assertRaisesRegex(ValueError, "no programs"):
            capacity_document(self.catalog, ranks=8)
        with self.assertRaisesRegex(ValueError, "communicator"):
            capacity_document(self.catalog, ranks=False)
        with self.assertRaisesRegex(TypeError, "RuntimeCatalog"):
            capacity_document("file")
