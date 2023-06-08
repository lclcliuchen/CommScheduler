import unittest
from pathlib import Path
from xml.etree import ElementTree as XML

from test_runtime_reader import _block, _document, _step

from msccl import (
    CustomRequest,
    FabricPlanMigration,
    Request,
    Slot,
    Topology,
    compile_plan,
    export_msccl_xml,
    inspect_custom_launch,
    read_msccl_xml,
    relabel_msccl_xml,
    relabel_topology,
    replay_plan,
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
                xml = export_msccl_xml(
                    original, protocol="LL128", inplace=inplace, batch=False
                )
                migration = relabel_msccl_xml(xml, iter(mapping))
                self.assertEqual(migration.source_to_target, mapping)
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
                program = read_msccl_xml(migration.xml)
                before = read_msccl_xml(xml)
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
                actual = verify_runtime_replay(
                    destination,
                    program,
                    ports.pack_inputs(inputs, elements_per_chunk=2),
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

    def test_cross_segment_batches_require_a_contiguous_mapped_span(self):
        plan = compile_plan(Topology.preset("ring", 3), Request("alltoall", 2))
        root = XML.fromstring(export_msccl_xml(plan))
        scratch = int(root[0].get("s_chunks"))
        root[0].set("s_chunks", str(scratch + 2))
        _step(_block(root[0]), "cpy", source=("i", 1), target=("s", scratch), count=2)
        valid = _document(root)
        validate_runtime_program(read_msccl_xml(valid))
        with self.assertRaisesRegex(
            ValueError, "rank 0.*src access spans reordered peer segments"
        ):
            relabel_msccl_xml(valid, (2, 0, 1))
        accepted = relabel_msccl_xml(valid, (1, 2, 0))
        start = XML.fromstring(accepted.xml)[1][-1][0].get("srcoff")
        self.assertEqual(start, "3")
        with self.assertRaisesRegex(ValueError, "rank mapping must be a permutation"):
            relabel_msccl_xml(valid, (0, 0, 1))

    def test_moves_custom_accumulator_ownership_and_its_contract(self):
        document = _MUTABLE_EXAMPLE.read_bytes()
        contract = CustomRequest((1, 1), ((), ((Slot(0, 0), Slot(1, 0)),)))
        with self.assertRaisesRegex(ValueError, "may not write its input buffer"):
            relabel_msccl_xml(document, (1, 0), request=contract)
        with self.assertRaisesRegex(ValueError, "requires a CustomRequest"):
            relabel_msccl_xml(document, (1, 0), allow_input_writes=True)
        moved = relabel_msccl_xml(
            document, (1, 0), request=contract, allow_input_writes=True
        )
        self.assertEqual(
            moved.request, CustomRequest((1, 1), (contract.output_sources[1], ()))
        )
        program = read_msccl_xml(moved.xml, allow_input_writes=True)
        launch = inspect_custom_launch(
            program, moved.request, count=2, dtype="int32", allow_input_writes=True
        )
        self.assertEqual(
            tuple(rank.written_input_chunks for rank in launch.by_rank), ((0,), ())
        )
        self.assertEqual(program.stats.traffic, ((0, 1, 0, 1),))
