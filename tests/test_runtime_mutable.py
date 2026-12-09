import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from test_runtime_protocol import _entry
from test_runtime_reader import _block, _document, _simple, _step

from commscheduler import (
    CatalogQuery,
    Request,
    RuntimeCatalog,
    RuntimeProtocol,
    Slot,
    Topology,
    compile_plan,
    export_commscheduler_xml,
    load_runtime_catalog,
    read_commscheduler_xml,
    replay_runtime_message,
    replay_runtime_program,
    validate_runtime_program,
)


def _legacy_reduce_scatter(protocol=RuntimeProtocol.SIMPLE):
    root = _simple("reduce_scatter", 3, [(3, 1, 0)] * 3)
    root.set("proto", protocol.value)
    for rank, gpu in enumerate(root):
        peers = [peer for peer in range(3) if peer != rank]
        for peer in peers:
            _step(_block(gpu, send=peer), "s", source=("i", peer))
        _step(
            _block(gpu, recv=peers[0]),
            "rrc",
            source=("i", rank),
            target=("i", rank),
            publish=1,
        )
        _step(
            _block(gpu, recv=peers[1]),
            "rrc",
            source=("i", rank),
            target=("i", rank),
            wait=(2, 0),
            publish=1,
        )
        _step(_block(gpu), "cpy", source=("i", rank), target=("o", 0), wait=(3, 0))
    return root


class RuntimeMutableTests(unittest.TestCase):
    def test_legacy_profiles_retain_original_scalar_slots_and_caller_buffers(self):
        inputs = [[2 + r * 100 + i for i in range(9)] for r in range(3)]
        original = [row.copy() for row in inputs]
        for protocol in RuntimeProtocol:
            with self.subTest(protocol=protocol):
                xml = _document(_legacy_reduce_scatter(protocol))
                with self.assertRaisesRegex(
                    ValueError, "may not write its input buffer"
                ):
                    read_commscheduler_xml(xml)
                program = read_commscheduler_xml(xml, allow_input_writes=True)
                stats = validate_runtime_program(program)
                self.assertTrue(stats.mutates_inputs)
                self.assertFalse(stats.inplace)
                replica = replay_runtime_message(
                    program,
                    CatalogQuery(
                        "reduce-scatter",
                        3,
                        3,
                        8,
                        protocol=protocol,
                        allow_input_writes=True,
                    ),
                    inputs,
                )
                self.assertEqual(
                    replica.values,
                    ((306, 309, 312), (315, 318, 321), (324, 327, 330)),
                )
                self.assertEqual(
                    replica.origins,
                    tuple(
                        tuple(
                            tuple(Slot(peer, index) for peer in range(3))
                            for index in range(rank * 3, rank * 3 + 3)
                        )
                        for rank in range(3)
                    ),
                )
                self.assertEqual(inputs, original)

    def test_different_column_and_duplicate_operands_fail_even_if_update_is_unused(
        self,
    ):
        root = _legacy_reduce_scatter()
        tail = root[0][0]
        _step(tail, "re", source=("i", 2), target=("i", 1))
        bad = read_commscheduler_xml(_document(root), allow_input_writes=True)
        with self.assertRaisesRegex(ValueError, "preserve the original input column"):
            validate_runtime_program(bad)

        root = _legacy_reduce_scatter()
        root[0].set("s_chunks", "1")
        tail = root[0][0]
        _step(tail, "cpy", source=("i", 1), target=("s", 0))
        _step(tail, "re", source=("s", 0), target=("i", 1))
        stale = read_commscheduler_xml(_document(root), allow_input_writes=True)
        with self.assertRaisesRegex(
            ValueError, "reduces an original input more than once"
        ):
            replay_runtime_program(stale, [[1, 2, 3], [4, 5, 6], [7, 8, 9]])

    def test_local_accumulation_accepts_received_contributors_in_scratch(self):
        root = _legacy_reduce_scatter()
        root[0].set("s_chunks", "1")
        first = root[0][2]
        first[0].set("type", "r")
        first[0].set("dstbuf", "s")
        first[0].set("hasdep", "0")
        _step(first, "re", source=("s", 0), target=("i", 0), publish=1)
        root[0][3][0].set("deps", "1")
        program = read_commscheduler_xml(_document(root), allow_input_writes=True)
        result = replay_runtime_program(program, [[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        self.assertEqual(result.values, ((12,), (15,), (18,)))
        self.assertEqual(result.origins[0], ((Slot(0, 0), Slot(1, 0), Slot(2, 0)),))

    def test_preserving_accumulator_rejects_overwrite_overlap_race_and_cycle(self):
        for opcode, source, pattern in (
            ("r", "0", "same input slot"),
            ("rrc", "1", "same input slot"),
            ("re", "0", "overlapping input and output ranges"),
        ):
            root = _legacy_reduce_scatter()
            root[0][2][0].set("type", opcode)
            root[0][2][0].set("srcoff", source)
            with (
                self.subTest(opcode=opcode),
                self.assertRaisesRegex(ValueError, pattern),
            ):
                read_commscheduler_xml(_document(root), allow_input_writes=True)

        root = _legacy_reduce_scatter()
        writer = root[0][3][0]
        writer.set("depid", "-1")
        writer.set("deps", "-1")
        race = read_commscheduler_xml(_document(root), allow_input_writes=True)
        with self.assertRaisesRegex(ValueError, "without ordering"):
            validate_runtime_program(race)

        root = _legacy_reduce_scatter()
        root[0][2][0].set("depid", "3")
        root[0][2][0].set("deps", "0")
        with self.assertRaisesRegex(
            ValueError, "dependency or bounded peer FIFO cycle"
        ):
            read_commscheduler_xml(_document(root), allow_input_writes=True)

    def test_catalog_requires_manifest_and_message_opt_ins(self):
        xml = _document(_legacy_reduce_scatter())
        with self.assertRaisesRegex(ValueError, "may not write its input buffer"):
            _entry(xml, "legacy")
        legacy = _entry(xml, "legacy", priority=2, allow_input_writes=True)
        plan = compile_plan(
            Topology.preset("complete", 3), Request("reduce-scatter", 1)
        )
        pure = _entry(export_commscheduler_xml(plan), "preserves-input")
        catalog = RuntimeCatalog((legacy, pure))
        denied = CatalogQuery("reduce-scatter", 3, 1, 4)
        allowed = CatalogQuery("reduce-scatter", 3, 1, 4, allow_input_writes=True)
        self.assertIs(catalog.select(denied), pure)
        self.assertIs(catalog.select(allowed), legacy)
        self.assertIn(
            "program writes to its separate input buffer",
            catalog.inspect(denied)[0].reasons,
        )
        with self.assertRaisesRegex(ValueError, "writes to its separate input buffer"):
            replay_runtime_message(legacy.program, denied, [[1, 2, 3]] * 3)
        self.assertEqual(
            replay_runtime_message(catalog, allowed, [[1, 2, 3]] * 3).values,
            ((3,), (6,), (9,)),
        )
        with tempfile.TemporaryDirectory() as directory:
            fixture = Path(directory) / legacy.asset
            fixture.write_text(xml)
            path = Path(directory) / "catalog.json"
            path.write_text(
                json.dumps(
                    {
                        "format": "commscheduler.runtime-catalog/v2",
                        "entries": [
                            {
                                "id": legacy.id,
                                "xml": legacy.asset,
                                "sha256": legacy.sha256,
                                "allow_input_writes": True,
                            }
                        ],
                    }
                )
            )
            manifest = load_runtime_catalog(path)
            self.assertIsNone(manifest.select(denied))
            self.assertEqual(manifest.select(allowed).id, legacy.id)

    def test_cli_reports_input_mutation_and_replays_only_after_permission(self):
        root = Path(__file__).resolve().parents[1]
        cli = [sys.executable, "-m", "commscheduler"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.xml"
            path.write_text(_document(_legacy_reduce_scatter()))
            inspection = subprocess.run(
                [*cli, "check-xml", str(path)],
                cwd=root,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(inspection.returncode, 2)
            self.assertIn("may not write its input buffer", inspection.stderr)
            checked = subprocess.check_output(
                [*cli, "check-xml", str(path), "--allow-input-writes"],
                cwd=root,
                text=True,
            )
            self.assertTrue(json.loads(checked)["mutates_inputs"])
            result = subprocess.check_output(
                [
                    *cli,
                    "replay-message",
                    "reduce-scatter",
                    "--xml",
                    str(path),
                    "--ranks",
                    "3",
                    "--count",
                    "1",
                    "--element-bytes",
                    "8",
                    "--inputs",
                    "-",
                    "--allow-input-writes",
                ],
                cwd=root,
                input="[[1,2,3],[4,5,6],[7,8,9]]",
                text=True,
            )
        self.assertEqual(json.loads(result)["values"], [[12], [15], [18]])


if __name__ == "__main__":
    unittest.main()
