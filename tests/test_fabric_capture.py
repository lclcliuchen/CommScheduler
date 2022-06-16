import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from test_cli import command
from test_fabric_io import named_layout_document

from msccl import Link, RankGroup
from msccl.fabric_io import load_fabric_layout, read_fabric_layout
from msccl.fabric_topology import RankLocation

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
