import unittest
from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree as XML

from test_runtime_reader import _block, _document, _step

from commscheduler import (
    CatalogQuery,
    CustomRequest,
    FabricPlanMigration,
    Request,
    Slot,
    Topology,
    compile_plan,
    export_commscheduler_xml,
    inspect_custom_launch,
    read_commscheduler_xml,
    relabel_commscheduler_xml,
    relabel_topology,
    replay_plan,
    replay_runtime_message,
    transplant_plan,
    validate_runtime_program,
    verify_runtime_replay,
)

_MUTABLE_EXAMPLE = (
    Path(__file__).resolve().parents[1] / "examples/mutable-custom-sum.xml"
)


class RuntimeMigrationTests(unittest.TestCase):
    def test_relabels_stock_layouts_without_changing_native_dependencies(self):
        graph = Topology.preset("ring", 3)
        mapping = (2, 0, 1)
        for name, inplace in (
            ("allreduce", False),
            ("allreduce", True),
            ("allgather", False),
            ("allgather", True),
            ("reduce-scatter", False),
            ("reduce-scatter", True),
            ("alltoall", False),
        ):
            with self.subTest(collective=name, inplace=inplace):
                original = compile_plan(graph, Request(name, 2))
                xml = export_commscheduler_xml(
                    original, protocol="LL128", inplace=inplace, batch=False
                )
                migration = relabel_commscheduler_xml(xml, iter(mapping))
                self.assertEqual(migration.source_to_target, mapping)
                self.assertEqual(migration.target_to_source, (1, 2, 0))
                self.assertIsNone(migration.request)
                target = relabel_topology(graph, mapping)
                destination = transplant_plan(original, target, mapping)
                ports = FabricPlanMigration(destination, mapping)
                inputs = tuple(
                    tuple(
                        rank * 100 + i
                        for i in range(original.request.input_count(3, rank) * 2)
                    )
                    for rank in range(3)
                )
                program = read_commscheduler_xml(migration.xml)
                before = read_commscheduler_xml(xml)
                self.assertEqual(program.stats.inplace, inplace)
                self.assertEqual(
                    tuple(program.stats.instructions[rank] for rank in mapping),
                    before.stats.instructions,
                )
                before_xml, after_xml = (
                    XML.fromstring(xml),
                    XML.fromstring(migration.xml),
                )
                for source, target in enumerate(mapping):
                    for left, right in zip(
                        before_xml[source], after_xml[target], strict=True
                    ):
                        self.assertEqual(left.get("id"), right.get("id"))
                        self.assertEqual(left.get("chan"), right.get("chan"))
                        for key in ("send", "recv"):
                            peer = int(left.get(key))
                            self.assertEqual(
                                int(right.get(key)), -1 if peer == -1 else mapping[peer]
                            )
                        for old_step, new_step in zip(left, right, strict=True):
                            for key in ("s", "type", "cnt", "depid", "deps", "hasdep"):
                                self.assertEqual(old_step.get(key), new_step.get(key))
                packed = migration.pack_inputs(inputs, elements_per_chunk=2)
                self.assertEqual(
                    packed, ports.pack_inputs(inputs, elements_per_chunk=2)
                )
                actual = verify_runtime_replay(
                    destination,
                    program,
                    packed,
                    dtype="int32",
                    elements_per_chunk=2,
                ).runtime
                restored = ports.restore_replay(actual)
                expected = replay_plan(
                    original, inputs, dtype="int32", elements_per_chunk=2
                )
                self.assertEqual(
                    (restored.values, restored.origins),
                    (expected.values, expected.origins),
                )
                direct = migration.restore_replay(actual)
                self.assertEqual(
                    (direct.values, direct.origins), (expected.values, expected.origins)
                )

    def test_cross_segment_batches_require_a_contiguous_mapped_span(self):
        plan = compile_plan(Topology.preset("ring", 3), Request("alltoall", 2))
        root = XML.fromstring(export_commscheduler_xml(plan))
        scratch = int(root[0].get("s_chunks"))
        root[0].set("s_chunks", str(scratch + 2))
        _step(_block(root[0]), "cpy", source=("i", 1), target=("s", scratch), count=2)
        valid = _document(root)
        validate_runtime_program(read_commscheduler_xml(valid))
        with self.assertRaisesRegex(
            ValueError, "rank 0.*src access spans reordered peer segments"
        ):
            relabel_commscheduler_xml(valid, (2, 0, 1))
        accepted = relabel_commscheduler_xml(valid, (1, 2, 0))
        start = XML.fromstring(accepted.xml)[1][-1][0].get("srcoff")
        self.assertEqual(start, "3")
        with self.assertRaisesRegex(ValueError, "rank mapping must be a permutation"):
            relabel_commscheduler_xml(valid, (0, 0, 1))

    def test_moves_custom_accumulator_ownership_and_its_contract(self):
        document = _MUTABLE_EXAMPLE.read_bytes()
        contract = CustomRequest((1, 1), ((), ((Slot(0, 0), Slot(1, 0)),)))
        with self.assertRaisesRegex(ValueError, "may not write its input buffer"):
            relabel_commscheduler_xml(document, (1, 0), request=contract)
        with self.assertRaisesRegex(ValueError, "requires a CustomRequest"):
            relabel_commscheduler_xml(document, (1, 0), allow_input_writes=True)
        moved = relabel_commscheduler_xml(
            document, (1, 0), request=contract, allow_input_writes=True
        )
        self.assertEqual(
            moved.request, CustomRequest((1, 1), (contract.output_sources[1], ()))
        )
        program = read_commscheduler_xml(moved.xml, allow_input_writes=True)
        launch = inspect_custom_launch(
            program, moved.request, count=2, dtype="int32", allow_input_writes=True
        )
        self.assertEqual(
            tuple(rank.written_input_chunks for rank in launch.by_rank), ((0,), ())
        )
        self.assertEqual(program.stats.traffic, ((0, 1, 0, 1),))
        inputs = ((17, -3), (23, 9))
        query = CatalogQuery(
            "custom",
            2,
            2,
            4,
            request=moved.request,
            dtype="int32",
            allow_input_writes=True,
        )
        replay = replay_runtime_message(
            program, query, moved.pack_inputs(inputs, elements_per_chunk=2)
        )
        restored = moved.restore_replay(replay)
        self.assertEqual(restored.values, ((), (40, 6)))
        self.assertEqual(
            restored.origins, ((), ((Slot(0, 0), Slot(1, 0)), (Slot(0, 1), Slot(1, 1))))
        )

    def test_replay_buffer_checks_reject_wrong_rows_width_and_origins(self):
        graph = Topology.preset("ring", 2)
        original = export_commscheduler_xml(compile_plan(graph, Request("allgather", 1)))
        moved = relabel_commscheduler_xml(original, (1, 0))
        inputs = ((11,), (47,))
        query = CatalogQuery("allgather", 2, 1, 4, dtype="int32")
        replay = replay_runtime_message(
            read_commscheduler_xml(moved.xml), query, moved.pack_inputs(inputs)
        )
        for invalid, diagnostic in (
            (replace(replay, values=((), ())), "buffer shape"),
            (replace(replay, origins=replay.origins[::-1][:1]), "rank count"),
            (replace(replay, elements_per_chunk=0), "elements per chunk"),
            (
                replace(replay, origins=(replay.origins[0][::-1], replay.origins[1])),
                "contributors differ",
            ),
        ):
            with self.subTest(diagnostic=diagnostic):
                with self.assertRaisesRegex(ValueError, diagnostic):
                    moved.restore_replay(invalid)
        with self.assertRaisesRegex(ValueError, "rank 1 requires 1 runtime input"):
            moved.pack_inputs(((11,), ()))
        with self.assertRaisesRegex(TypeError, "requires a runtime replay result"):
            moved.restore_replay(replay.values)
