import unittest
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as XML

from msccl.catalog import (
    CatalogEntry,
    CatalogQuery,
    RuntimeCatalog,
    load_runtime_catalog,
)
from msccl.catalog_capacity import message_spans, preserving_max_bytes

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
