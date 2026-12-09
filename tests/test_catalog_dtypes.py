import json
import subprocess
import sys
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from commscheduler import (
    CatalogEntry,
    CatalogQuery,
    DType,
    Request,
    RuntimeCatalog,
    Topology,
    compile_plan,
    export_commscheduler_xml,
    load_runtime_catalog,
    replay_runtime_message,
)


def tagged_entry(name, *, chunks=1, protocol="Simple", **limits):
    plan = compile_plan(Topology.preset("line", 2), Request("allreduce", chunks))
    xml = export_commscheduler_xml(plan, protocol=protocol).encode()
    return CatalogEntry(name, f"{name}.xml", sha256(xml).hexdigest(), xml, **limits)


class DatatypeCatalogTests(unittest.TestCase):
    def test_cli_infers_the_width_and_selects_the_requested_datatype(self):
        plan = compile_plan(Topology.preset("line", 2), Request("allreduce", 1))
        xml = export_commscheduler_xml(plan).encode()
        digest = sha256(xml).hexdigest()
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "program.xml").write_bytes(xml)
            manifest = root / "catalog.json"
            entries = [
                {"id": dtype, "xml": "program.xml", "sha256": digest, "dtypes": [dtype]}
                for dtype in ("float16", "bfloat16")
            ]
            manifest.write_text(
                json.dumps({"format": "commscheduler.runtime-catalog/v2", "entries": entries})
            )
            selection = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "commscheduler",
                    "select-runtime",
                    str(manifest),
                    "allreduce",
                    "--ranks",
                    "2",
                    "--count",
                    "1",
                    "--dtype",
                    "float16",
                ],
                check=True,
                text=True,
                capture_output=True,
            )
            result = json.loads(selection.stdout)
            self.assertEqual(
                (result["dtype"], result["message_bytes"], result["selected"]["id"]),
                ("float16", 2, "float16"),
            )
            replay = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "commscheduler",
                    "replay-message",
                    "allreduce",
                    "--catalog",
                    str(manifest),
                    "--inputs",
                    "-",
                    "--ranks",
                    "2",
                    "--count",
                    "1",
                    "--dtype",
                    "bfloat16",
                ],
                input="[[1.00390625], [0]]",
                check=True,
                text=True,
                capture_output=True,
            )
            result = json.loads(replay.stdout)
            self.assertEqual(
                (result["dtype"], result["catalog_id"], result["values"]),
                ("bfloat16", "bfloat16", [[1.0], [1.0]]),
            )

    def test_datatype_selects_the_program_and_its_cpu_arithmetic(self):
        half = tagged_entry("half", protocol="LL128", dtypes=("float16",), priority=5)
        brain = tagged_entry("brain", dtypes=("bfloat16",), priority=5)
        fallback = tagged_entry("fallback")
        catalog = RuntimeCatalog((brain, half, fallback))
        query = CatalogQuery("allreduce", 2, 1, 2)
        typed = CatalogQuery("allreduce", 2, 1, 2, dtype="bfloat16")
        inputs = ((1 + 2.0**-8,), (0.0,))
        float16 = replay_runtime_message(catalog, query, inputs, dtype="float16")
        bfloat16 = replay_runtime_message(catalog, typed, inputs)
        unspecified = replay_runtime_message(catalog, query, inputs)
        self.assertEqual(
            (float16.catalog_id, bfloat16.catalog_id, unspecified.catalog_id),
            ("half", "brain", "fallback"),
        )
        self.assertEqual(float16.values, ((1 + 2.0**-8,),) * 2)
        self.assertEqual(bfloat16.values, ((1.0,),) * 2)
        self.assertEqual(float16.origins, bfloat16.origins)
        with self.assertRaisesRegex(ValueError, "differs from the query datatype"):
            replay_runtime_message(catalog, typed, inputs, dtype="float16")

    def test_equal_priority_datatypes_with_the_same_width_remain_distinct(self):
        half = tagged_entry("half", protocol="LL128", dtypes=("float16",), priority=5)
        brain = tagged_entry("brain", dtypes=("bfloat16",), priority=5)
        fallback = tagged_entry("fallback")
        catalog = RuntimeCatalog((fallback, half, brain))
        half_call = CatalogQuery("allreduce", 2, 4, 2, dtype="float16")
        brain_call = CatalogQuery("allreduce", 2, 4, 2, dtype="bfloat16")
        self.assertIs(catalog.select(half_call), half)
        self.assertIs(catalog.select(brain_call), brain)
        self.assertIs(catalog.select(CatalogQuery("allreduce", 2, 4, 2)), fallback)
        self.assertEqual(half_call.dtype, DType.FLOAT16)
        self.assertEqual(half_call.message_bytes, brain_call.message_bytes)
        self.assertIn(
            "program does not support bfloat16",
            next(
                match.reasons
                for match in catalog.inspect(brain_call)
                if match.id == "half"
            ),
        )
        self.assertEqual(half.first_compatible_bytes(2, dtype="float16"), 2)
        self.assertIsNone(half.first_compatible_bytes(2, dtype="bfloat16"))
        self.assertIsNone(half.first_compatible_bytes(2))

    def test_conflict_requires_both_a_common_datatype_and_aligned_bytes(self):
        half = tagged_entry("half", dtypes=("float16",), max_bytes=3)
        wide = tagged_entry("wide", chunks=2, max_bytes=3)
        RuntimeCatalog((half, wide))
        promoted = tagged_entry("promoted", chunks=2, max_bytes=5, dtypes=("float16",))
        with self.assertRaisesRegex(ValueError, "overlap at 4 bytes"):
            RuntimeCatalog(
                (
                    promoted,
                    tagged_entry("both", dtypes=("bfloat16", "float16"), max_bytes=5),
                )
            )
        with self.assertRaisesRegex(ValueError, "overlap at 2 bytes"):
            RuntimeCatalog((half, tagged_entry("unknown", max_bytes=3)))

    def test_manifest_retains_typed_entries_and_rejects_bad_datatypes(self):
        plan = compile_plan(Topology.preset("line", 2), Request("allreduce", 1))
        document = export_commscheduler_xml(plan).encode()
        row = {
            "id": "fp32",
            "xml": "width.xml",
            "sha256": sha256(document).hexdigest(),
            "dtypes": ["float32"],
        }
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "width.xml").write_bytes(document)
            path = root / "catalog.json"

            def reload(value):
                path.write_text(
                    json.dumps(
                        {"format": "commscheduler.runtime-catalog/v2", "entries": [value]}
                    )
                )
                return load_runtime_catalog(path)

            selected = reload(row).select(
                CatalogQuery("allreduce", 2, 1, 4, dtype="float32")
            )
            self.assertEqual(selected.dtypes, (DType.FLOAT32,))
            with self.assertRaisesRegex(ValueError, "nonempty list"):
                reload({**row, "dtypes": []})
            with self.assertRaisesRegex(ValueError, "must be unique"):
                reload({**row, "dtypes": ["float32", "float32"]})
            with self.assertRaisesRegex(ValueError, "not a valid DType"):
                reload({**row, "dtypes": ["float5"]})
            with self.assertRaisesRegex(
                ValueError, "unreachable byte window for float32"
            ):
                reload({**row, "max_bytes": 4})

    def test_datatype_requires_its_explicit_element_width(self):
        with self.assertRaisesRegex(ValueError, "float16 replay requires 2 bytes"):
            CatalogQuery("allreduce", 2, 1, 4, dtype="float16")
