import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from xml.etree import ElementTree as XML

from commscheduler import (
    CatalogQuery,
    CustomRequest,
    Request,
    Slot,
    Topology,
    compile_plan,
    export_commscheduler_xml,
    load_runtime_catalog,
)
from commscheduler.catalog import CATALOG_FORMAT
from commscheduler.io import custom_collective_document
from commscheduler.native_config import verify_native_config, write_native_config

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class NativeConfigTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.path = self.root / "catalog.json"
        self.output = self.root / "native config"
        self.entries = []

    def save(self):
        self.path.write_text(
            json.dumps({"format": CATALOG_FORMAT, "entries": self.entries}),
            encoding="utf-8",
        )
        return self.path

    def add(
        self, name, collective="allgather", ranks=2, *, chunks=1, upper=128, dtype=None
    ):
        plan = compile_plan(
            Topology.preset("complete", ranks), Request(collective, chunks)
        )
        document = export_commscheduler_xml(plan, max_bytes=upper).encode()
        asset = self.root / f"{name}.xml"
        asset.write_bytes(document)
        row = {"id": name, "xml": asset.name, "sha256": sha256(document).hexdigest()}
        if dtype is not None:
            row["dtypes"] = [dtype]
        self.entries.append(row)
        return row

    def test_writes_native_windows_in_portable_priority_order(self):
        original = _EXAMPLES / "runtime-catalog/catalog.json"
        catalog = load_runtime_catalog(original)
        deployment = write_native_config(original, self.output)
        self.assertEqual(deployment.path.name, "commscheduler-config.xml")
        self.assertEqual(deployment.path.parent, self.output.resolve())
        root = XML.parse(deployment.path).getroot()
        self.assertEqual(root.tag, "commscheduler_algos")
        self.assertEqual(
            [entry.id for entry in deployment.registrations], ["wide", "basic"]
        )
        sources = []
        for native, spec, entry in zip(
            root, deployment.registrations, catalog.entries, strict=True
        ):
            path = Path(native.get("path"))
            self.assertEqual(native.tag, "load")
            self.assertEqual(path.name, f"program-{entry.sha256}.xml")
            self.assertEqual(
                path.read_bytes(), (original.parent / entry.asset).read_bytes()
            )
            self.assertEqual(native.get("proto"), entry.program.stats.protocol.value)
            self.assertEqual(int(native.get("minbytes")), entry.min_bytes)
            self.assertEqual(int(native.get("maxbytes")), spec.max_bytes)
            algorithm = XML.parse(path).getroot()
            sources.append(
                (entry.id, native.attrib, int(algorithm.get("nchunksperloop")))
            )
        for width in (1, 2, 4, 8):
            for count in range(1, 70):
                size = width * count
                selected = next(
                    (
                        name
                        for name, native, stride in sources
                        if int(native["minbytes"]) <= size < int(native["maxbytes"])
                        and count % stride == 0
                    ),
                    None,
                )
                match = catalog.select(CatalogQuery("allreduce", 2, count, width))
                self.assertEqual(selected, match.id if match is not None else None)

    def test_limit_is_four_programs_per_communicator(self):
        for ranks, collective in (
            (2, "allgather"),
            (2, "allreduce"),
            (2, "reduce-scatter"),
            (2, "alltoall"),
            (3, "alltoall"),
        ):
            self.add(f"{collective}-{ranks}", collective, ranks)
        result = write_native_config(self.save(), self.output)
        self.assertEqual(
            sorted(item.ranks for item in result.registrations), [2, 2, 2, 2, 3]
        )
        extra = self.add("extra", "allgather", 2)
        extra["priority"] = 1
        destination = self.root / "overflow"
        with self.assertRaisesRegex(ValueError, "at most 4 entries for 2 ranks"):
            write_native_config(self.save(), destination)
        self.assertFalse(destination.exists())

    def test_rejects_typed_or_custom_registrations_and_an_empty_catalog(self):
        with self.assertRaisesRegex(ValueError, "at least one catalog entry"):
            write_native_config(self.save(), self.output)
        self.add("typed", dtype="float32")
        with self.assertRaisesRegex(ValueError, "'typed'.*datatype filter"):
            write_native_config(self.save(), self.output)
        request = CustomRequest((1, 1), ((), ((Slot(0, 0), Slot(1, 0)),)))
        asset = self.root / "owned.xml"
        document = (_EXAMPLES / "mutable-custom-sum.xml").read_bytes()
        asset.write_bytes(document)
        self.entries[:] = [
            {
                "id": "owned",
                "xml": asset.name,
                "sha256": sha256(document).hexdigest(),
                "request": custom_collective_document(request),
                "allow_input_writes": True,
            }
        ]
        with self.assertRaisesRegex(ValueError, "'owned'.*custom buffer contract"):
            write_native_config(self.save(), self.output)
        self.assertFalse(self.output.exists())

    def test_rejects_a_signed_selector_window_that_depends_on_scalar_width(self):
        self.add("wide-reduction", "allreduce", ranks=1, upper=1 << 34)
        with self.assertRaisesRegex(
            ValueError, "cannot preserve its byte window across native scalar widths"
        ):
            write_native_config(self.save(), self.output)
        self.assertFalse(self.output.exists())

    def test_allgather_admits_only_windows_aligned_in_bytes_and_scalars(self):
        row = self.add("split-gather", chunks=2)
        row.update(min_bytes=8, max_bytes=9)
        with self.assertRaisesRegex(
            ValueError, "unaligned scalar chunks at native AllGather width 4"
        ):
            write_native_config(self.save(), self.output)
        self.assertFalse(self.output.exists())
        row.update(min_bytes=32, max_bytes=33)
        result = write_native_config(self.save(), self.output)
        self.assertEqual(
            (result.registrations[0].min_bytes, result.registrations[0].max_bytes),
            (32, 33),
        )

    def test_rejects_paths_the_native_xml_parser_cannot_open(self):
        self.add("stock")
        for name, reason in (
            ("x" * 220, "UTF-8 bytes"),
            ("quoted&name", "escaped XML"),
        ):
            with self.subTest(name=name):
                destination = self.root / name
                with self.assertRaisesRegex(ValueError, reason):
                    write_native_config(self.save(), destination)
                self.assertFalse(destination.exists())

    def test_failed_native_publication_cleans_its_own_assets(self):
        self.add("stock")
        with (
            patch.object(Path, "hardlink_to", side_effect=OSError("unavailable")),
            self.assertRaisesRegex(OSError, "unavailable"),
        ):
            write_native_config(self.save(), self.output)
        self.assertFalse(self.output.exists())
        result = write_native_config(self.path, self.output)
        original = result.path.read_bytes()
        with self.assertRaises(FileExistsError):
            write_native_config(self.path, self.output)
        self.assertEqual(result.path.read_bytes(), original)

    def test_verification_checks_ordered_windows_and_the_asset_snapshot(self):
        original = _EXAMPLES / "runtime-catalog/catalog.json"
        published = write_native_config(original, self.output)
        self.assertEqual(verify_native_config(original, published.path), published)
        xml = published.path.read_bytes()
        altered = XML.fromstring(xml)
        altered[:] = list(reversed(altered))
        published.path.write_bytes(XML.tostring(altered))
        with self.assertRaisesRegex(ValueError, "native configuration differs"):
            verify_native_config(original, published.path)
        published.path.write_bytes(xml)
        asset = self.output / published.registrations[0].asset
        asset.write_bytes(asset.read_bytes().replace(b"<algo", b"<other", 1))
        with self.assertRaisesRegex(ValueError, "differs from its catalog digest"):
            verify_native_config(original, published.path)

    def test_verification_rejects_changed_locations_and_paths_outside_the_bundle(self):
        self.add("checked")
        published = write_native_config(self.save(), self.output)
        relocated = self.root / "different"
        self.output.rename(relocated)
        with self.assertRaisesRegex(ValueError, "native configuration differs"):
            verify_native_config(self.path, relocated / published.path.name)
        relocated.rename(self.output)
        asset = self.output / published.registrations[0].asset
        asset.unlink()
        asset.symlink_to(self.root / "checked.xml")
        with self.assertRaisesRegex(ValueError, "escapes its directory"):
            verify_native_config(self.path, published.path)
