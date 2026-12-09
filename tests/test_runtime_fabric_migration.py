import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from test_cli import command
from test_fabric_migration import _layouts
from test_fabric_replacement import RETIRED, SPARE, spare_fixture

from commscheduler import (
    Request,
    Slot,
    Topology,
    broadcast_as_custom_plan,
    compile_distributed_alltoall,
    compile_plan,
    composed_fabric_document,
    export_commscheduler_xml,
    migrate_fabric_xml,
    read_commscheduler_xml,
    relabel_commscheduler_xml,
)
from commscheduler.runtime_reader import replay_runtime_program


class RuntimeFabricMigrationTests(unittest.TestCase):
    def test_preserves_asymmetric_directed_fabric_resources_and_peer_fifo(self):
        source, target = _layouts()
        plan = compile_distributed_alltoall(source.topology, source.groups).plan
        document = export_commscheduler_xml(plan, channels=2, batch=False)
        observed = migrate_fabric_xml(document, source, target)
        mapping = (3, 4, 0, 1, 2)
        self.assertEqual(observed, relabel_commscheduler_xml(document, mapping))

        before = read_commscheduler_xml(document)
        after = read_commscheduler_xml(observed.xml)
        self.assertEqual(
            tuple(
                sorted(
                    (chan, mapping[src], mapping[dst], count)
                    for chan, src, dst, count in before.stats.traffic
                )
            ),
            after.stats.traffic,
        )
        altered_topology = replace(target.topology, capacity_groups=())
        with self.assertRaisesRegex(
            ValueError, "does not preserve the target topology"
        ):
            migrate_fabric_xml(
                document, source, replace(target, topology=altered_topology)
            )

    def test_checks_declared_peer_links_and_actual_rank_count(self):
        source, _ = _layouts()
        with self.assertRaisesRegex(
            ValueError, "rank count differs from the source fabric"
        ):
            plan = compile_plan(Topology.preset("complete", 2), Request("allgather", 1))
            migrate_fabric_xml(export_commscheduler_xml(plan), source, source)
        with self.assertRaisesRegex(
            ValueError, "declares links absent from the source fabric: 0->2"
        ):
            plan = compile_plan(Topology.preset("complete", 5), Request("alltoall", 1))
            migrate_fabric_xml(export_commscheduler_xml(plan), source, source)

    def test_named_spare_is_explicit_and_keeps_a_rooted_custom_program(self):
        plan, source, _ = spare_fixture()
        target = replace(source, locations=(*source.locations[:3], SPARE))
        original = broadcast_as_custom_plan(plan)
        xml = export_commscheduler_xml(original)
        with self.assertRaisesRegex(ValueError, "same device locations"):
            migrate_fabric_xml(xml, source, target, request=original.request)
        moved = migrate_fabric_xml(
            xml,
            source,
            target,
            request=original.request,
            replacements=((RETIRED, SPARE),),
        )
        result = replay_runtime_program(
            read_commscheduler_xml(moved.xml), ((19, -31), (), (), ()), request=moved.request
        )
        self.assertEqual(result.values, ((19, -31),) * 4)
        self.assertEqual(result.origins, (((Slot(0, 0),), (Slot(0, 1),)),) * 4)
        self.assertEqual(moved.restore_replay(result), result)

    def test_cli_maps_devices_from_checked_fabric_bundles(self):
        source, target = _layouts()
        plan = compile_plan(source.topology, Request("allgather", 1))
        document = export_commscheduler_xml(plan, batch=False)
        with TemporaryDirectory() as folder:
            before = Path(folder) / "old.json"
            after = Path(folder) / "new.json"
            for path, fabric in ((before, source), (after, target)):
                path.write_text(
                    json.dumps(composed_fabric_document(fabric)), encoding="utf-8"
                )
            moved = command(
                "relabel-xml",
                "-",
                "--fabric",
                before,
                after,
                "--format",
                "bundle",
                stdin=document,
            )
            self.assertEqual(moved.returncode, 0, moved.stderr)
            bundle = json.loads(moved.stdout)
            self.assertEqual(bundle["source_to_target"], [3, 4, 0, 1, 2])
            self.assertEqual(bundle["target_to_source"], [2, 3, 4, 0, 1])
            self.assertIsNone(bundle["spec"])
            self.assertEqual(
                bundle["xml"], migrate_fabric_xml(document, source, target).xml
            )
        invalid = command(
            "relabel-xml",
            "-",
            "--mapping",
            0,
            1,
            "--replace-device",
            "host1",
            "old",
            "host1",
            "new",
        )
        self.assertEqual(invalid.returncode, 2)
        self.assertIn("--replace-device requires --fabric", invalid.stderr)
