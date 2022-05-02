import unittest
from dataclasses import FrozenInstanceError
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as XML

from msccl.catalog import CatalogEntry, load_runtime_catalog
from msccl.catalog_memory import entry_scratch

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
