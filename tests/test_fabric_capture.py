import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from test_cli import command
from test_fabric_io import named_layout_document

from commscheduler import (
    CapacityGroup,
    Link,
    RankGroup,
    compile_distributed_alltoall,
    parse_nvidia_smi_topology,
    replay_plan,
)
from commscheduler.fabric_io import load_fabric_layout, read_fabric_layout
from commscheduler.fabric_topology import RankLocation

_CAPTURE = b"""    GPU2 GPU0 NIC0 CPU Affinity NUMA Affinity
GPU2 X NV2 PIX 0-31 0
GPU0 NV3 X PHB 0-31 0
NIC0 PIX PHB X
Legend:
  X = Self
"""


def _capture_layout(reference):
    document = named_layout_document()
    document["hosts"][0] = {"name": "rack/a", "leader": "GPU0", "capture": reference}
    return document


class FabricCaptureTests(unittest.TestCase):
    def test_peer_probe_removes_local_links_after_preserving_shared_group_limits(self):
        source = Path(__file__).resolve().parents[1] / "examples/fabric-two-hosts"
        with TemporaryDirectory() as folder:
            capture_dir = Path(folder)
            for name in ("left.txt", "right.txt"):
                (capture_dir / name).write_bytes((source / name).read_bytes())
            data = b"GPU1 GPU4 GPU7\nGPU4 OK X OK\nGPU7 U OK X\nGPU1 X OK OK\n"
            (capture_dir / "gpu-peers.txt").write_bytes(data)
            named = json.loads((source / "layout.json").read_text(encoding="utf-8"))
            reference = {"path": "gpu-peers.txt", "sha256": sha256(data).hexdigest()}
            named["hosts"][1]["capture"]["peer_access"] = [reference]
            named["capacity_groups"].append(
                {
                    "name": "right-shared",
                    "capacity": 1,
                    "links": [
                        [["right-host", "GPU7"], ["right-host", "GPU1"]],
                        [["right-host", "GPU7"], ["right-host", "GPU4"]],
                    ],
                }
            )
            fabric = read_fabric_layout(named, capture_directory=capture_dir)
            self.assertNotIn(Link(2, 4), fabric.topology.links)
            self.assertNotIn(Link(4, 2), fabric.topology.links)
            self.assertIn(Link(1, 2, 2, 5), fabric.topology.links)
            self.assertIn(Link(4, 0, 1, 8), fabric.topology.links)
            self.assertIn(
                CapacityGroup("right-shared", 1, ((2, 3),)),
                fabric.topology.capacity_groups,
            )
            distributed = compile_distributed_alltoall(fabric.topology, fabric.groups)
            route = next(
                route
                for route in distributed.routes
                if (route.source, route.target) == (2, 4)
            )
            self.assertEqual(route.path, (2, 3, 4))
            inputs = tuple(
                tuple(100 * rank + offset for offset in range(5)) for rank in range(5)
            )
            self.assertEqual(
                replay_plan(distributed.plan, inputs).values,
                tuple(
                    tuple(100 * source + target for source in range(5))
                    for target in range(5)
                ),
            )
            reference["sha256"] = "0" * 64
            with self.assertRaisesRegex(
                ValueError, "peer access capture checksum differs"
            ):
                read_fabric_layout(named, capture_directory=capture_dir)
            reference["path"] = "../gpu-peers.txt"
            with self.assertRaisesRegex(ValueError, "relative local .txt path"):
                read_fabric_layout(named, capture_directory=capture_dir)

    def test_selected_capture_devices_preserve_physical_direction_in_new_order(self):
        imported = parse_nvidia_smi_topology(_CAPTURE.decode("utf-8"))
        selected = imported.select_devices(("GPU0", "GPU2"))
        self.assertEqual(selected.gpu_labels, ("GPU0", "GPU2"))
        self.assertEqual(selected.topology.links, (Link(0, 1, 3), Link(1, 0, 2)))
        for labels, pattern in (
            ((), "at least one device"),
            (("GPU0", "GPU0"), "must be distinct"),
            (("GPU8",), "unknown GPU label 'GPU8'"),
        ):
            with (
                self.subTest(labels=labels),
                self.assertRaisesRegex(ValueError, pattern),
            ):
                imported.select_devices(labels)

    def test_selected_devices_keep_gateway_labels_and_change_comm_rank_ids(self):
        root = Path(__file__).resolve().parents[1] / "examples/fabric-two-hosts"
        named = json.loads((root / "layout.json").read_text(encoding="utf-8"))
        named["hosts"][1]["capture"]["devices"] = ["GPU1", "GPU7"]
        fabric = read_fabric_layout(named, capture_directory=root)
        self.assertEqual(
            fabric.locations[2:],
            (RankLocation("right-host", "GPU1"), RankLocation("right-host", "GPU7")),
        )
        self.assertEqual(fabric.groups[1], RankGroup(3, (2, 3)))
        self.assertIn(Link(1, 3, 2, 5), fabric.topology.links)
        self.assertIn(Link(2, 0, 1, 8), fabric.topology.links)
        plan = compile_distributed_alltoall(fabric.topology, fabric.groups).plan
        data = tuple(tuple(rank * 10 + peer for peer in range(4)) for rank in range(4))
        self.assertEqual(
            replay_plan(plan, data).values,
            tuple(tuple(row[peer] for row in data) for peer in range(4)),
        )

    def test_import_topology_cli_respects_order_and_rejects_unknown_devices(self):
        with TemporaryDirectory() as folder:
            capture = Path(folder) / "capture.txt"
            capture.write_bytes(_CAPTURE)
            output = Path(folder) / "topology.json"
            result = command(
                "import-topology", capture, "--devices", "GPU0", "GPU2", "-o", output
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            content = output.read_text(encoding="utf-8")
            topology = json.loads(content)
            self.assertEqual(topology["ranks"], 2)
            self.assertEqual(
                [
                    (link["source"], link["target"], link["capacity"])
                    for link in topology["links"]
                ],
                [(0, 1, 3), (1, 0, 2)],
            )

            result = command(
                "import-topology", capture, "--devices", "GPU8", "-o", output
            )
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("unknown GPU label 'GPU8'", result.stderr)
            self.assertEqual(output.read_text(encoding="utf-8"), content)

    def test_saved_capture_resolves_relative_to_layout_and_retains_gpu_labels(self):
        with TemporaryDirectory() as folder:
            parent = Path(folder)
            (parent / "captures").mkdir()
            (parent / "captures" / "node.txt").write_bytes(_CAPTURE)
            layout = parent / "fabric.json"
            layout.write_text(
                json.dumps(
                    _capture_layout(
                        {
                            "path": "captures/node.txt",
                            "sha256": sha256(_CAPTURE).hexdigest(),
                        }
                    )
                ),
                encoding="utf-8",
            )
            fabric = load_fabric_layout(layout)
            result = command("compose-fabric", layout, "--format", "ranks")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                json.loads(result.stdout)[1],
                {"rank": 1, "host": "rack/a", "device": "GPU0"},
            )
        self.assertEqual(
            fabric.locations[:2],
            (RankLocation("rack/a", "GPU2"), RankLocation("rack/a", "GPU0")),
        )
        self.assertEqual(fabric.groups[0], RankGroup(1, (0, 1)))
        self.assertIn(Link(0, 1, 2, 1), fabric.topology.links)
        self.assertIn(Link(1, 0, 3, 1), fabric.topology.links)
        self.assertIn(Link(1, 2, 2, 5), fabric.topology.links)

    def test_capture_checksum_is_optional_and_checks_the_saved_bytes_when_present(self):
        with TemporaryDirectory() as folder:
            capture = Path(folder) / "saved.txt"
            capture.write_bytes(_CAPTURE)
            plain = _capture_layout({"path": "saved.txt"})
            self.assertEqual(
                read_fabric_layout(plain, capture_directory=folder).topology.ranks, 5
            )
            for digest, pattern in (
                ("BAD", "lowercase hexadecimal"),
                ("0" * 64, "checksum differs"),
            ):
                with (
                    self.subTest(digest=digest),
                    self.assertRaisesRegex(ValueError, pattern),
                ):
                    read_fabric_layout(
                        _capture_layout({"path": "saved.txt", "sha256": digest}),
                        capture_directory=folder,
                    )

    def test_layout_accepts_one_local_description_per_host(self):
        with self.assertRaisesRegex(ValueError, "require a capture directory"):
            read_fabric_layout(_capture_layout({"path": "saved.txt"}))
        redundant = _capture_layout({"path": "saved.txt"})
        redundant["hosts"][0]["devices"] = ["GPU2", "GPU0"]
        with self.assertRaisesRegex(ValueError, "supplies both"):
            read_fabric_layout(redundant)

    def test_rejects_capture_paths_outside_the_layout_directory(self):
        with TemporaryDirectory() as folder:
            parent = Path(folder)
            common = parent / "common"
            common.mkdir()
            outside = parent / "outside.txt"
            outside.write_bytes(_CAPTURE)
            with self.assertRaisesRegex(ValueError, "relative local .txt path"):
                read_fabric_layout(
                    _capture_layout({"path": "../outside.txt"}),
                    capture_directory=common,
                )
            try:
                (common / "symlink.txt").symlink_to(outside)
            except OSError:
                self.skipTest("local symlinks are unavailable")
            with self.assertRaisesRegex(ValueError, "within the layout directory"):
                read_fabric_layout(
                    _capture_layout({"path": "symlink.txt"}), capture_directory=common
                )
