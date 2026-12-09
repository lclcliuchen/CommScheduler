import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from test_cli import command

from commscheduler import (
    CapacityGroup,
    Link,
    Request,
    compile_plan,
    parse_nvidia_peer_access,
    replay_plan,
    restrict_nvidia_peer_access,
)
from commscheduler.io import read_topology
from commscheduler.topology_import import parse_nvidia_smi_topology

_TOPOLOGY = Path(__file__).resolve().parents[1] / "examples/numa-dual-socket.txt"
_PEERS = """
        GPU2 GPU8 GPU0
GPU8      OK    X  CNS
GPU0      OK   OK    X
GPU2       X   OK   OK
Legend:
  X = Self
  OK = Status Ok
"""


class PeerAccessTests(unittest.TestCase):
    def setUp(self):
        topology = parse_nvidia_smi_topology(_TOPOLOGY.read_text(encoding="utf-8"))
        self.imported = topology.select_devices(("GPU8", "GPU0", "GPU2"))

    def test_capture_matches_gpu_identity_and_conservatively_uses_both_ordered_cells(
        self,
    ):
        report = parse_nvidia_peer_access(_PEERS)
        self.assertEqual(report.gpu_labels, ("GPU2", "GPU8", "GPU0"))
        self.assertEqual(
            report.statuses, (("X", "OK", "OK"), ("OK", "X", "CNS"), ("OK", "OK", "X"))
        )
        topology = replace(
            self.imported.topology,
            capacity_groups=(
                CapacityGroup("port", 1, ((0, 1), (0, 2), (2, 1))),
                CapacityGroup("unavailable", 2, ((1, 0),)),
            ),
        )
        source = replace(self.imported, topology=topology)
        restricted = restrict_nvidia_peer_access(source, (report,))
        self.assertEqual(restricted.gpu_labels, source.gpu_labels)
        self.assertEqual(restricted.affinities, source.affinities)
        self.assertEqual(
            restricted.topology.links,
            tuple(
                link
                for link in topology.links
                if (link.source, link.target) not in {(0, 1), (1, 0)}
            ),
        )
        self.assertIn(Link(1, 2, 2, 1), restricted.topology.links)
        self.assertIn(Link(2, 1, 1, 1), restricted.topology.links)
        self.assertEqual(
            restricted.topology.capacity_groups,
            (CapacityGroup("port", 1, ((0, 2), (2, 1))),),
        )
        plan = compile_plan(restricted.topology, Request("allgather", 1))
        self.assertEqual(replay_plan(plan, ((1,), (3,), (5,))).values, ((1, 3, 5),) * 3)

    def test_multiple_reports_intersect_without_adding_edges(self):
        full = parse_nvidia_peer_access(_PEERS.replace("CNS", "OK"))
        self.assertIs(
            restrict_nvidia_peer_access(self.imported, (full,)), self.imported
        )
        second = parse_nvidia_peer_access(
            _PEERS.replace("OK   OK    X", "U    OK    X")
        )
        restricted = restrict_nvidia_peer_access(self.imported, (full, second))
        self.assertEqual(
            {(link.source, link.target) for link in restricted.topology.links},
            {(0, 2), (2, 0)},
        )
        with self.assertRaisesRegex(ValueError, "cannot reach .*1"):
            compile_plan(restricted.topology, Request("broadcast", 1, 0))

    def test_missing_gpus_and_invalid_probe_input_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing communicator devices.*GPU2"):
            restrict_nvidia_peer_access(
                self.imported,
                (parse_nvidia_peer_access("GPU0 GPU8\nGPU0 X OK\nGPU8 OK X\n"),),
            )
        with self.assertRaisesRegex(TypeError, "ImportedNvidiaTopology"):
            restrict_nvidia_peer_access(self.imported.topology, ())
        with self.assertRaisesRegex(TypeError, "NvidiaPeerAccess records"):
            restrict_nvidia_peer_access(self.imported, ("missing",))
        with self.assertRaisesRegex(TypeError, "must be text"):
            parse_nvidia_peer_access(b"GPU0")

    def test_table_rejects_unknown_gpu_mismatched_shape_and_bad_status_tokens(self):
        for text, message in (
            ("", "must contain NVIDIA GPU labels"),
            ("GPU0 GPU0\nGPU0 X X\n", "repeats a GPU column"),
            ("GPU0\nGPU1 X\n", "unexpected peer access row"),
            ("GPU0\nGPU0 X\nGPU0 X\n", "repeats row"),
            ("GPU0 GPU1\nGPU0 X OK\n", "missing GPU rows"),
            ("GPU0 GPU1\nGPU0 X\nGPU1 OK X\n", "one complete row"),
            ("GPU0\nGPU0 OK\n", "diagonal.*must be X"),
            ("GPU0 GPU1\nGPU0 X ?\nGPU1 OK X\n", "invalid peer access status"),
        ):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, message):
                parse_nvidia_peer_access(text)

    def test_cli_uses_ordered_devices_and_multiple_reports_with_one_stdin_source(self):
        with TemporaryDirectory() as directory:
            capture = Path(directory) / "access.txt"
            capture.write_text(_PEERS, encoding="utf-8")
            result = command(
                "import-topology",
                _TOPOLOGY,
                "--devices",
                "GPU8",
                "GPU0",
                "GPU2",
                "--peer-access",
                capture,
                "--peer-access",
                "-",
                stdin=_PEERS,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            expected = restrict_nvidia_peer_access(
                self.imported, (parse_nvidia_peer_access(_PEERS),)
            )
            self.assertEqual(
                read_topology(json.loads(result.stdout)), expected.topology
            )
        invalid = command("import-topology", "-", "--peer-access", "-", stdin=_PEERS)
        self.assertEqual(invalid.returncode, 2, invalid.stderr)
        self.assertIn("only one input document", invalid.stderr)
