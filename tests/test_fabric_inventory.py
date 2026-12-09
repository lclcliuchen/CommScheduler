import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from test_cli import command
from test_gpu_inventory import _UUID_A, _UUID_B, _UUID_C

from commscheduler import (
    CapacityGroup,
    Link,
    RankGroup,
    RankLocation,
    Request,
    Slot,
    compile_plan,
    export_commscheduler_xml,
    migrate_fabric_plan,
    read_commscheduler_xml,
    verify_runtime_replay,
)
from commscheduler.fabric_io import (
    composed_fabric_document,
    read_composed_fabric,
    read_fabric_layout,
)

_SOURCE = "GPU7 GPU4 GPU1\nGPU7 X NV2 NV1\nGPU4 NV3 X NV2\nGPU1 NV4 NV1 X\n"
_TARGET = "GPU0 GPU3 GPU6\nGPU6 NV2 NV3 X\nGPU3 NV1 X NV2\nGPU0 X NV4 NV1\n"


def _asset(directory, name, text):
    content = text.encode("utf-8")
    (directory / name).write_bytes(content)
    return {"path": name, "sha256": sha256(content).hexdigest()}


def _reference(directory, name, capture, indices):
    inventory = "\n".join(
        f"{index},{uuid},0000:{bus:02x}:00.0"
        for bus, (index, uuid) in enumerate(
            zip(indices, (_UUID_A, _UUID_B, _UUID_C), strict=True), start=16
        )
    )
    return {
        **_asset(directory, f"{name}.txt", capture),
        "inventory": _asset(directory, f"{name}.csv", inventory),
    }


def _layout(reference):
    return {
        "format": "commscheduler.fabric-layout/v2",
        "hosts": [{"name": "node", "leader": _UUID_A, "capture": reference}],
    }


class FabricInventoryTests(unittest.TestCase):
    def test_migration_keeps_directed_links_and_origins_after_reenumeration(self):
        with TemporaryDirectory() as folder:
            parent = Path(folder)
            source = read_fabric_layout(
                _layout(_reference(parent, "before", _SOURCE, (7, 4, 1))),
                capture_directory=parent,
            )
            target = read_fabric_layout(
                _layout(_reference(parent, "after", _TARGET, (3, 6, 0))),
                capture_directory=parent,
            )
        self.assertEqual(
            tuple(rank.device for rank in source.locations), (_UUID_A, _UUID_B, _UUID_C)
        )
        self.assertEqual(
            tuple(rank.device for rank in target.locations), (_UUID_C, _UUID_A, _UUID_B)
        )
        self.assertEqual(source.groups, (RankGroup(0, (0, 1, 2)),))
        self.assertEqual(target.groups, (RankGroup(1, (0, 1, 2)),))
        self.assertIn(Link(0, 1, 4), target.topology.links)
        self.assertIn(Link(1, 0, 1), target.topology.links)
        self.assertEqual(read_composed_fabric(composed_fabric_document(target)), target)

        plan = compile_plan(source.topology, Request("alltoall", 1))
        migration = migrate_fabric_plan(plan, source, target)
        self.assertEqual(migration.source_to_target, (1, 2, 0))
        values = tuple(
            tuple(rank * 100 + offset for offset in range(6)) for rank in range(3)
        )
        checked = verify_runtime_replay(
            migration.plan,
            read_commscheduler_xml(export_commscheduler_xml(migration.plan)),
            migration.pack_inputs(values, elements_per_chunk=2),
            dtype="int32",
            elements_per_chunk=2,
        )
        restored = migration.restore_replay(checked.runtime)
        self.assertEqual(
            restored.values,
            tuple(
                tuple(
                    values[src][dst * 2 + lane] for src in range(3) for lane in range(2)
                )
                for dst in range(3)
            ),
        )
        self.assertEqual(
            restored.origins,
            tuple(
                tuple(
                    (Slot(src, dst * 2 + lane),)
                    for src in range(3)
                    for lane in range(2)
                )
                for dst in range(3)
            ),
        )

    def test_inter_host_links_accept_uuid_and_capture_aliases_with_peer_limits(self):
        assets = Path(__file__).resolve().parents[1] / "examples/fabric-two-hosts"
        with TemporaryDirectory() as folder:
            parent = Path(folder)
            for name in ("left.txt", "right.txt"):
                (parent / name).write_bytes((assets / name).read_bytes())
            layout = json.loads((assets / "layout.json").read_text(encoding="utf-8"))
            inventory = f"7,{_UUID_A},0000:01:00.0\n4,{_UUID_B},0000:02:00.0\n1,{_UUID_C},0000:03:00.0\n"
            peers = "GPU1 GPU4 GPU7\nGPU4 OK X OK\nGPU7 U OK X\nGPU1 X OK OK\n"
            layout["hosts"][1]["leader"] = "GPU7"
            layout["hosts"][1]["capture"].update(
                inventory=_asset(parent, "devices.csv", inventory),
                peer_access=[_asset(parent, "peers.txt", peers)],
            )
            layout["links"][0]["target"][1] = _UUID_A
            shared_fabric = layout["capacity_groups"][0]
            shared_fabric["links"].append(
                [["right-host", "GPU7"], ["right-host", _UUID_C]]
            )
            file = parent / "layout.json"
            file.write_text(json.dumps(layout), encoding="utf-8")
            result = command("compose-fabric", file)
            self.assertEqual(result.returncode, 0, result.stderr)
            fabric = read_composed_fabric(json.loads(result.stdout))
        self.assertEqual(
            fabric.locations[1:3],
            (RankLocation("left-host", "GPU0"), RankLocation("right-host", _UUID_A)),
        )
        self.assertEqual(fabric.groups[1], RankGroup(2, (2, 3, 4)))
        self.assertIn(Link(1, 2, 2, 5), fabric.topology.links)
        self.assertIn(Link(4, 0, 1, 8), fabric.topology.links)
        self.assertFalse(
            any(
                (link.source, link.target) in {(2, 4), (4, 2)}
                for link in fabric.topology.links
            )
        )
        self.assertIn(
            CapacityGroup("shared-fabric", 1, ((1, 2), (4, 0))),
            fabric.topology.capacity_groups,
        )

    def test_inventory_checks_local_files_checksums_and_selected_devices(self):
        with TemporaryDirectory() as folder:
            parent = Path(folder)
            reference = _reference(parent, "node", _SOURCE, (7, 4, 1))
            reference["devices"] = ["GPU4", "GPU7"]
            layout = _layout(reference)
            fabric = read_fabric_layout(layout, capture_directory=parent)
            self.assertEqual(fabric.groups, (RankGroup(1, (0, 1)),))
            self.assertEqual(
                tuple(rank.device for rank in fabric.locations), (_UUID_B, _UUID_A)
            )

            inventory = reference["inventory"]
            reference["inventory"] = {**inventory, "sha256": "0" * 64}
            with self.assertRaisesRegex(ValueError, "GPU inventory checksum differs"):
                read_fabric_layout(layout, capture_directory=parent)
            reference["inventory"] = {"path": "../node.csv"}
            with self.assertRaisesRegex(ValueError, "relative local .csv path"):
                read_fabric_layout(layout, capture_directory=parent)
            reference["inventory"] = inventory
            layout["hosts"].append(
                {"name": "other", "leader": "GPU7", "capture": reference}
            )
            with self.assertRaisesRegex(ValueError, "distinct physical GPU UUIDs"):
                read_fabric_layout(layout, capture_directory=parent)
