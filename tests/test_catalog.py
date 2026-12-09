import json
import unittest
from dataclasses import FrozenInstanceError
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as XML

from test_runtime_reader import _block, _simple, _step

from commscheduler import (
    CustomRequest,
    Link,
    Request,
    Slot,
    Topology,
    compile_plan,
    export_commscheduler_xml,
    replay_runtime_program,
)
from commscheduler.catalog import (
    CATALOG_FORMAT,
    CatalogEntry,
    CatalogQuery,
    RuntimeCatalog,
    load_runtime_catalog,
)
from commscheduler.io import custom_collective_document

_FIXTURE = Path(__file__).resolve().parents[1] / "examples" / "runtime-catalog"


def _export(kind="allreduce", ranks=2, chunks=1):
    plan = compile_plan(Topology.preset("complete", ranks), Request(kind, chunks))
    return export_commscheduler_xml(plan, max_bytes=128).encode()


def _entry(identifier, xml=None, **fields):
    document = _export() if xml is None else xml
    return CatalogEntry(
        identifier,
        f"{identifier}.xml",
        sha256(document).hexdigest(),
        document,
        **fields,
    )


class CatalogTests(unittest.TestCase):
    def test_aligned_message_ranges_match_exhaustive_call_selection(self):
        for kind in ("allreduce", "allgather", "alltoall", "reduce-scatter"):
            entry = _entry("plan", _export(kind, chunks=3), min_bytes=7, max_bytes=113)
            catalog = RuntimeCatalog((entry,))
            for width in (1, 2, 4, 8):
                with self.subTest(kind=kind, width=width):
                    calls = (
                        CatalogQuery(kind, 2, count, width) for count in range(1, 130)
                    )
                    expected = [
                        q.message_bytes for q in calls if catalog.select(q) is entry
                    ]
                    sizes = entry.compatible_message_bytes(width)
                    self.assertIsInstance(sizes, range)
                    self.assertEqual(list(sizes), expected)
                    self.assertEqual(entry.first_compatible_bytes(width), expected[0])

    def test_aligned_ranges_preserve_dtype_exclusions_and_empty_windows(self):
        entry = _entry("typed", min_bytes=17, max_bytes=21, dtypes=("float32",))
        self.assertFalse(entry.compatible_message_bytes(4))
        self.assertFalse(entry.compatible_message_bytes(4, dtype="int32"))
        self.assertEqual(list(entry.compatible_message_bytes(4, dtype="float32")), [20])
        with self.assertRaisesRegex(ValueError, "requires 4"):
            entry.compatible_message_bytes(8, dtype="float32")
        untyped = _entry("short", min_bytes=9, max_bytes=10)
        self.assertFalse(untyped.compatible_message_bytes(8))

    def test_example_windows_priority_and_alignment_fallback(self):
        catalog = load_runtime_catalog(_FIXTURE / "catalog.json")
        cases = (
            (3, None),
            (4, "basic"),
            (7, "basic"),
            (8, "wide"),
            (9, "basic"),
            (16, None),
        )
        for count, expected in cases:
            with self.subTest(count=count):
                query = CatalogQuery("allreduce", 2, count, 4)
                entry = catalog.select(query)
                self.assertEqual(None if entry is None else entry.id, expected)
        both = catalog.inspect(CatalogQuery("allreduce", 2, 8, 4))
        self.assertEqual(
            [(match.id, match.compatible, match.selected) for match in both],
            [
                ("wide", True, True),
                ("basic", True, False),
            ],
        )
        self.assertIn("higher-priority", both[1].reasons[0])
        self.assertEqual(
            replay_runtime_program(
                catalog.entries[0].program, [[4, 6], [8, 11]]
            ).values,
            ((12, 17),) * 2,
        )

    def test_byte_boundaries_and_alignment_aware_equal_priority_conflicts(self):
        even = _entry("even", _export(chunks=2), min_bytes=3, max_bytes=6)
        triples = _entry("triples", _export(chunks=3), min_bytes=3, max_bytes=6)
        catalog = RuntimeCatalog((triples, even))
        self.assertEqual(
            catalog.select(CatalogQuery("allreduce", 2, 3, 1)).id, "triples"
        )
        self.assertEqual(catalog.select(CatalogQuery("allreduce", 2, 4, 1)).id, "even")
        self.assertIsNone(catalog.select(CatalogQuery("allreduce", 2, 6, 1)))
        self.assertEqual(even.first_compatible_bytes(2), 4)
        self.assertIsNone(triples.first_compatible_bytes(2))
        with self.assertRaisesRegex(
            ValueError, "overlap at 6 bytes with equal priority"
        ):
            RuntimeCatalog(
                (
                    _entry("even", _export(chunks=2), min_bytes=3, max_bytes=7),
                    _entry("triples", _export(chunks=3), min_bytes=3, max_bytes=7),
                )
            )
        with self.assertRaisesRegex(ValueError, "unreachable byte window"):
            _entry("zero", _export(chunks=3), min_bytes=1, max_bytes=3)

    def test_rank_multiplier_alignment_and_directed_link_compatibility(self):
        kinds = ("allgather", "alltoall", "reduce-scatter")
        catalog = RuntimeCatalog(
            tuple(_entry(kind, _export(kind, chunks=2)) for kind in kinds)
        )
        for kind in kinds:
            with self.subTest(kind=kind):
                bad = CatalogQuery(kind, 2, 1, 8)
                good = CatalogQuery(kind, 2, 2, 8)
                self.assertEqual((bad.total_elements, bad.message_bytes), (2, 16))
                self.assertIsNone(
                    catalog.select(bad)
                )  # Raw bytes align but element count does not.
                match = next(item for item in catalog.inspect(bad) if item.id == kind)
                self.assertIn(
                    "total elements do not divide evenly into loop chunks",
                    match.reasons,
                )
                self.assertEqual(catalog.select(good).id, kind)
                self.assertEqual(catalog.select(good).first_compatible_bytes(8), 32)
        query = CatalogQuery("allgather", 2, 2, 8, topology=Topology(2, (Link(0, 1),)))
        self.assertIsNone(catalog.select(query))
        self.assertIn(
            "required directed links are missing: 1->0",
            catalog.inspect(query)[0].reasons,
        )
        self.assertIsNone(catalog.select(CatalogQuery("allgather", 1, 2, 8)))

    def test_catalog_selects_exact_inplace_layout(self):
        inplace = _simple("allgather", 2, [(1, 2, 0)] * 2, inplace=True)
        for rank, peer in ((0, 1), (1, 0)):
            block = _block(inplace[rank], peer, peer)
            _step(block, "s", source=("o", rank))
            _step(block, "r", target=("o", peer))
        shared = _entry("aliased", XML.tostring(inplace))
        packed = _entry("separate", _export("allgather"))
        catalog = RuntimeCatalog((packed, shared))
        self.assertEqual(
            catalog.select(CatalogQuery("allgather", 2, 1, 4, inplace=True)).id,
            "aliased",
        )
        self.assertEqual(
            catalog.select(CatalogQuery("allgather", 2, 1, 4)).id, "separate"
        )
        self.assertEqual(
            replay_runtime_program(shared.program, [[7], [-4]]).values, ((7, -4),) * 2
        )
        unsupported = _simple("alltoall", 1, [(1, 1, 0)], inplace=True)
        with self.assertRaisesRegex(ValueError, "in-place alltoall is unavailable"):
            _entry("unsupported", XML.tostring(unsupported))

    def test_custom_programs_require_distinct_exact_provenance_contracts(self):
        topology = Topology.preset("complete", 2)
        keep = CustomRequest((1, 1), (((Slot(0, 0),),), ((Slot(1, 0),),)))
        swap = CustomRequest((1, 1), (((Slot(1, 0),),), ((Slot(0, 0),),)))
        assets = tuple(
            export_commscheduler_xml(compile_plan(topology, request)).encode()
            for request in (keep, swap)
        )
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            entries = []
            for identifier, request, document in zip(
                ("keep", "swap"), (keep, swap), assets, strict=True
            ):
                filename = f"{identifier}.xml"
                (root / filename).write_bytes(document)
                entries.append(
                    {
                        "id": identifier,
                        "xml": filename,
                        "sha256": sha256(document).hexdigest(),
                        "request": custom_collective_document(request),
                    }
                )
            manifest = root / "catalog.json"
            manifest.write_text(
                json.dumps({"format": CATALOG_FORMAT, "entries": entries})
            )
            catalog = load_runtime_catalog(manifest)
            selected = catalog.select(CatalogQuery("custom", 2, 1, 4, request=swap))
            self.assertEqual(selected.id, "swap")
            self.assertEqual(
                replay_runtime_program(
                    selected.program, [[5], [9]], request=swap
                ).values,
                ((9,), (5,)),
            )
            self.assertEqual(
                catalog.select(CatalogQuery("custom", 2, 1, 4, request=keep)).id, "keep"
            )
        with self.assertRaisesRegex(
            ValueError, "custom runtime XML requires a CustomRequest"
        ):
            _entry("missing-contract", assets[0])
        with self.assertRaisesRegex(ValueError, "incorrect collective provenance"):
            _entry("wrong-contract", assets[0], request=swap)

    def test_rejects_bad_manifest_digest_xml_bytes_and_asset_escape(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / "example"
            directory.mkdir()
            manifest = directory / "catalog.json"
            document = _export()
            external = root / "external.xml"
            external.write_bytes(document)
            (directory / "escape.xml").symlink_to(external)
            real = directory / "real.xml"
            real.write_bytes(document)
            spec = {"id": "example", "sha256": sha256(document).hexdigest()}

            def load(filename, **changes):
                manifest.write_text(
                    json.dumps(
                        {
                            "format": CATALOG_FORMAT,
                            "entries": [{**spec, "xml": filename, **changes}],
                        }
                    )
                )
                return load_runtime_catalog(manifest)

            for outside in (
                "https://example.com/real.xml",
                "../external.xml",
                "/tmp/external.xml",
            ):
                with (
                    self.subTest(outside=outside),
                    self.assertRaisesRegex(ValueError, "relative local"),
                ):
                    load(outside)
            with self.assertRaisesRegex(ValueError, "escapes the manifest directory"):
                load("escape.xml")
            with self.assertRaisesRegex(ValueError, "regular local file"):
                load("absent.xml")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                load("real.xml", sha256="0" * 64)
            saved = load("real.xml")
            real.write_bytes(document + b" ")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                load_runtime_catalog(manifest)
            self.assertEqual(saved.entries[0].program.stats.ranks, 2)
            manifest.write_text('{"format":"a","format":"b","entries":[]}')
            with self.assertRaisesRegex(ValueError, "repeats key"):
                load_runtime_catalog(manifest)
        with self.assertRaisesRegex(ValueError, "expected runtime XML <algo>"):
            _entry("invalid-xml", b"<wrong/>")

    def test_catalog_and_nested_runtime_layout_are_immutable(self):
        loaded = load_runtime_catalog(_FIXTURE / "catalog.json")
        entry = loaded.entries[0]
        with self.assertRaises(FrozenInstanceError):
            entry.priority = 17
        with self.assertRaises(FrozenInstanceError):
            loaded.entries = ()
        with self.assertRaises(TypeError):
            entry.program._layouts[0].declared["i"] = 100
        reversed_entries = RuntimeCatalog(tuple(reversed(loaded.entries)))
        self.assertEqual(loaded, reversed_entries)
        self.assertEqual(hash(loaded), hash(reversed_entries))
        self.assertIsNone(RuntimeCatalog(()).select(CatalogQuery("allreduce", 2, 1, 4)))

    def test_rejects_invalid_query_and_entry_constraints(self):
        for fields, error in (
            (("broadcast", 2, 1, 4), "unsupported catalog collective"),
            ((False, 2, 1, 4), "collective must be text"),
            (("allreduce", 0, 1, 4), "rank count"),
            (("allreduce", 2, True, 4), "call count"),
            (("allreduce", 2, 1, 3), "element_bytes"),
            (("allreduce", 2, 1 << 62, 8), "signed runtime size range"),
            (("custom", 2, 1, 4), "require a CustomRequest"),
        ):
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, error):
                CatalogQuery(*fields)
        with self.assertRaisesRegex(ValueError, "inplace must"):
            CatalogQuery("allreduce", 2, 1, 4, inplace=1)
        with self.assertRaisesRegex(ValueError, "topology must match"):
            CatalogQuery("allreduce", 2, 1, 4, topology=Topology(1, ()))
        with self.assertRaisesRegex(ValueError, "fit inside the XML byte window"):
            _entry("oversized", max_bytes=129)
        with self.assertRaisesRegex(ValueError, "entry id"):
            _entry("bad:identifier")
        with self.assertRaisesRegex(ValueError, "signed 32-bit"):
            _entry("priority", priority=True)
        with self.assertRaisesRegex(ValueError, "64 lowercase"):
            CatalogEntry("test", "test.xml", "x" * 64, _export())
        with self.assertRaisesRegex(ValueError, "ids must be unique"):
            RuntimeCatalog((_entry("duplicate"), _entry("duplicate")))
        with self.assertRaisesRegex(ValueError, "validated CatalogEntry"):
            RuntimeCatalog(("entry",))
        with self.assertRaisesRegex(ValueError, "selection requires"):
            RuntimeCatalog(()).select(None)
        with self.assertRaisesRegex(ValueError, "inspection requires"):
            RuntimeCatalog(()).inspect(None)
