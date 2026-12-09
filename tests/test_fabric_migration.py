import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from test_cli import command
from test_fabric_topology import _heterogeneous_fabric

from commscheduler import (
    CustomRequest,
    Request,
    Slot,
    compile_distributed_alltoall,
    compile_plan,
    expand_plan_instances,
    export_commscheduler_xml,
    read_commscheduler_xml,
    replay_plan,
    verify_runtime_replay,
)
from commscheduler.fabric_io import composed_fabric_document
from commscheduler.fabric_migration import migrate_fabric_plan
from commscheduler.fabric_topology import RankLocation, compose_fabric
from commscheduler.io import plan_document, read_plan


def _layouts():
    hosts, links, groups = _heterogeneous_fabric()
    return compose_fabric(hosts, links, groups), compose_fabric(
        tuple(reversed(hosts)), links, groups
    )


def _inputs(plan, width):
    ranks = plan.topology.ranks
    return tuple(
        tuple(
            rank * 100 + index
            for index in range(width * plan.request.input_count(ranks, rank))
        )
        for rank in range(ranks)
    )


class FabricMigrationTests(unittest.TestCase):
    def test_reorders_peer_data_and_origin_slots_under_native_xml_replay(self):
        original, moved = _layouts()
        plan = compile_distributed_alltoall(original.topology, original.groups).plan
        migration = migrate_fabric_plan(plan, original, moved)
        self.assertEqual(migration.source_to_target, (3, 4, 0, 1, 2))
        self.assertEqual(migration.target_to_source, (2, 3, 4, 0, 1))
        source = _inputs(plan, 2)
        packed = migration.pack_inputs(source, elements_per_chunk=2)
        self.assertEqual(packed[0], (204, 205, 206, 207, 208, 209, 200, 201, 202, 203))

        # The runtime uses twice the loop chunks, while callers keep the same flat buffers.
        physical = expand_plan_instances(migration.plan, 2, layout="blocked")
        xml = export_commscheduler_xml(physical, channels=2)
        checked = verify_runtime_replay(
            migration.plan,
            read_commscheduler_xml(xml),
            packed,
            dtype="int32",
            elements_per_chunk=2,
        )
        self.assertEqual(checked.runtime.elements_per_chunk, 1)
        restored = migration.restore_replay(checked.runtime)
        reference = replay_plan(plan, source, elements_per_chunk=2, dtype="int32")
        self.assertEqual(restored.values, reference.values)
        self.assertEqual(restored.origins, reference.origins)
        self.assertEqual(restored.elements_per_chunk, 2)

    def test_preserves_other_collective_layouts_under_named_reranking(self):
        original, moved = _layouts()
        custom = CustomRequest(
            (2, 0, 1, 0, 2),
            (((Slot(4, 0),),), (), ((Slot(0, 1), Slot(4, 1)), (Slot(2, 0),)), (), ()),
        )
        for request in (
            Request("allgather", 2),
            Request("reduce-scatter", 1),
            Request("allreduce", 2),
            Request("broadcast", 2, root=0),
            custom,
        ):
            with self.subTest(request=request):
                plan = compile_plan(original.topology, request)
                migration = migrate_fabric_plan(plan, original, moved)
                inputs = _inputs(plan, 2)
                moved_inputs = migration.pack_inputs(inputs, elements_per_chunk=2)
                before = replay_plan(plan, inputs, elements_per_chunk=2)
                after = replay_plan(migration.plan, moved_inputs, elements_per_chunk=2)
                restored = migration.restore_replay(after)
                self.assertEqual(
                    (restored.values, restored.origins), (before.values, before.origins)
                )

    def test_rejects_changed_names_and_invalid_replay_origins(self):
        original, moved = _layouts()
        plan = compile_plan(original.topology, Request("allgather", 1))
        wrong = replace(
            moved, locations=(RankLocation("rack-b", "GPU9"), *moved.locations[1:])
        )
        with self.assertRaisesRegex(ValueError, "same device locations"):
            migrate_fabric_plan(plan, original, wrong)
        migration = migrate_fabric_plan(plan, original, moved)
        with self.assertRaisesRegex(ValueError, "values"):
            migration.pack_inputs(((1, 2),) * 5)
        result = replay_plan(migration.plan, migration.pack_inputs(_inputs(plan, 1)))
        invalid_first = ((Slot(0, 1),), *result.origins[0][1:])
        wrong_origin = replace(result, origins=(invalid_first, *result.origins[1:]))
        with self.assertRaisesRegex(
            ValueError, "outside the destination input buffers"
        ):
            migration.restore_replay(wrong_origin)

    def test_restore_rejects_in_range_contributors_that_belong_to_a_different_output(
        self,
    ):
        source, target = _layouts()
        plan = compile_plan(source.topology, Request("allgather", 1))
        migration = migrate_fabric_plan(plan, source, target)
        values = migration.pack_inputs(_inputs(plan, 2), elements_per_chunk=2)
        replay = replay_plan(migration.plan, values, elements_per_chunk=2)
        for alternative in ((Slot(1, 0),), (Slot(0, 1),), (Slot(0, 0), Slot(0, 0))):
            with self.subTest(contributors=alternative):
                first = (alternative, *replay.origins[0][1:])
                forged = replace(replay, origins=(first, *replay.origins[1:]))
                with self.assertRaisesRegex(
                    ValueError, "destination plan at rank 0 scalar 0"
                ):
                    migration.restore_replay(forged)

    def test_cli_extracts_a_plan_and_packs_its_original_peer_buffers(self):
        original, moved = _layouts()
        plan = compile_distributed_alltoall(original.topology, original.groups).plan
        expected = migrate_fabric_plan(plan, original, moved)
        source_values = _inputs(plan, 2)
        with TemporaryDirectory() as directory:
            source, target, schedule = (
                Path(directory) / filename
                for filename in ("source.json", "target.json", "schedule.json")
            )
            for path, document in (
                (source, composed_fabric_document(original)),
                (target, composed_fabric_document(moved)),
                (schedule, plan_document(plan)),
            ):
                path.write_text(json.dumps(document), encoding="utf-8")
            args = ("migrate-fabric-plan", schedule, source, target)
            migrated = command(*args)
            self.assertEqual(migrated.returncode, 0, migrated.stderr)
            self.assertEqual(read_plan(json.loads(migrated.stdout)), expected.plan)
            mapping = command(*args, "--format", "mapping")
            self.assertEqual(mapping.returncode, 0, mapping.stderr)
            self.assertEqual(
                tuple(json.loads(mapping.stdout)["source_to_target"]),
                expected.source_to_target,
            )
            payload = command(
                *args,
                "--format",
                "inputs",
                "--inputs",
                "-",
                "--elements-per-chunk",
                2,
                stdin=json.dumps(source_values),
            )
            self.assertEqual(payload.returncode, 0, payload.stderr)
            self.assertEqual(
                tuple(map(tuple, json.loads(payload.stdout))),
                expected.pack_inputs(source_values, elements_per_chunk=2),
            )
            missing = command(*args, "--format", "inputs")
            self.assertEqual(missing.returncode, 2)
            self.assertIn("--format inputs requires --inputs", missing.stderr)
