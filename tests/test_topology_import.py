import json
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from commscheduler import Link, Request, Topology, compile_plan, replay_plan, validate
from commscheduler.__main__ import main
from commscheduler.io import read_topology, topology_document
from commscheduler.topology_import import NvidiaAffinity, parse_nvidia_smi_topology

_MIXED_CAPTURE = """
          NIC0 GPU4 DD0 GPU1 GPU9 CPU Affinity NUMA Affinity GPU NUMA ID
NIC0      X    NODE PXB PXB  SYS
GPU9      SYS  PHB  SYS PXB  X    24-47,72-95 1 N/A
GPU4      NODE X    PIX NV12 SYS  0-23,48-71  0 0
DD0       PXB  PIX  X   PHB  SYS
GPU1      PXB  NV2  PHB X    NODE N/A         N/A N/A

Legend:
NV# = Bonded NVLinks

NIC Legend:
NIC0: synthetic0
"""


class NvidiaTopologyImportTests(unittest.TestCase):
    def test_cli_accepts_file_and_stdin_and_writes_a_planner_topology(self):
        expected = parse_nvidia_smi_topology(_MIXED_CAPTURE).topology
        with TemporaryDirectory() as directory:
            capture = Path(directory) / "capture.txt"
            output = Path(directory) / "topology.json"
            capture.write_text(_MIXED_CAPTURE, encoding="utf-8")
            for source in (str(capture), "-"):
                with (
                    self.subTest(source=source),
                    patch("sys.stdin", StringIO(_MIXED_CAPTURE)),
                ):
                    main(["import-topology", source, "-o", str(output)])
                    exported = json.loads(output.read_text(encoding="utf-8"))
                    self.assertEqual(read_topology(exported), expected)

    def test_cli_preserves_original_file_if_import_fails(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "topology.json"
            original = "existing topology"
            output.write_text(original, encoding="utf-8")
            with (
                patch("sys.stdin", StringIO("GPU0 GPU1\nGPU0 X\n")),
                redirect_stderr(StringIO()) as error,
                self.assertRaises(SystemExit) as exit_event,
            ):
                main(["import-topology", "-", "-o", str(output)])
            self.assertEqual(exit_event.exception.code, 2)
            self.assertIn("wrong number of fields", error.getvalue())
            self.assertEqual(output.read_text(encoding="utf-8"), original)

    def test_mixed_matrix_preserves_column_order_and_direction(self):
        imported = parse_nvidia_smi_topology(_MIXED_CAPTURE)
        self.assertEqual(imported.gpu_labels, ("GPU4", "GPU1", "GPU9"))
        self.assertEqual(
            imported.topology,
            Topology(
                3,
                (
                    Link(0, 1, 12, 1),
                    Link(0, 2, 1, 6),
                    Link(1, 0, 2, 1),
                    Link(1, 2, 1, 5),
                    Link(2, 0, 1, 4),
                    Link(2, 1, 1, 3),
                ),
            ),
        )
        self.assertEqual(imported.topology.capacity_groups, ())
        self.assertEqual(
            read_topology(topology_document(imported.topology)), imported.topology
        )

    def test_affinities_follow_gpu_identity_through_column_and_rank_reordering(self):
        imported = parse_nvidia_smi_topology(_MIXED_CAPTURE)
        self.assertEqual(
            imported.affinities,
            (
                NvidiaAffinity("0-23,48-71", "0", "0"),
                NvidiaAffinity(),
                NvidiaAffinity("24-47,72-95", "1"),
            ),
        )
        selected = imported.select_devices(["GPU9", "GPU4"])
        self.assertEqual(
            selected.affinities, (imported.affinities[2], imported.affinities[0])
        )

    def test_old_and_partial_affinity_fields_keep_the_graph_without_guessing_positions(
        self,
    ):
        capture = (
            "GPU0 GPU1 GPU NUMA ID CPU Affinity NUMA Affinity\n"
            "GPU0 X NV1 N/A 0-15 2\n"
            "GPU1 NV1 X 16-31 5\n"
        )
        imported = parse_nvidia_smi_topology(capture)
        self.assertEqual(
            imported.affinities, (NvidiaAffinity("0-15", "2"), NvidiaAffinity())
        )
        self.assertEqual(imported.topology, Topology.preset("complete", 2))

    def test_tabular_affinity_retains_blanks_and_space_separated_core_ranges(self):
        capture = (
            "\tGPU0\tGPU1\tGPU NUMA ID\tCPU Affinity\tNUMA Affinity\n"
            "GPU0\tX\tNV1\t\t0-7, 16-23\t0\n"
            "GPU1\tNV1\tX\t8\t\t1\n"
        )
        imported = parse_nvidia_smi_topology(capture)
        self.assertEqual(
            imported.affinities,
            (NvidiaAffinity("0-7, 16-23", "0"), NvidiaAffinity(None, "1", "8")),
        )
        self.assertEqual(imported.topology, Topology.preset("complete", 2))

    def test_accepts_tabs_crlf_and_old_affinity_columns(self):
        capture = (
            "\ufeff\tGPU0\tGPU1\tCPU Affinity\tNUMA Affinity\r\n"
            "GPU0\tX\tPIX\t0-15\t0\r\n"
            "GPU1\tPXB\tX\t16-31\t1\r\n"
        )
        imported = parse_nvidia_smi_topology(capture)
        self.assertEqual(
            imported.topology, Topology(2, (Link(0, 1, 1, 2), Link(1, 0, 1, 3)))
        )

    def test_single_gpu_with_no_reported_affinity_values(self):
        imported = parse_nvidia_smi_topology(
            "GPU0 CPU Affinity NUMA Affinity\nGPU0 X\n"
        )
        self.assertEqual(imported.gpu_labels, ("GPU0",))
        self.assertEqual(imported.topology, Topology(1, ()))

    def test_nv1_complete_matrix_matches_complete_preset_and_collective(self):
        capture = "GPU0 GPU1 GPU2\nGPU0 X NV1 NV1\nGPU1 NV1 X NV1\nGPU2 NV1 NV1 X\n"
        topology = parse_nvidia_smi_topology(capture).topology
        preset = Topology.preset("complete", 3)
        self.assertEqual(topology, preset)
        request = Request("allgather", 1)
        plan = compile_plan(topology, request)
        self.assertEqual(plan, compile_plan(preset, request))
        self.assertEqual(replay_plan(plan, [[4], [6], [9]]).values, ((4, 6, 9),) * 3)

    def test_imported_weighting_prefers_nvlink_and_pcie_over_system_route(self):
        capture = "GPU0 GPU1 GPU2\nGPU0 X NV2 SYS\nGPU1 NV2 X PIX\nGPU2 SYS PIX X\n"
        topology = parse_nvidia_smi_topology(capture).topology
        plan = compile_plan(topology, Request("broadcast", 3, 0))
        routes = {(op.source.rank, op.target.rank) for row in plan.rounds for op in row}
        self.assertEqual(routes, {(0, 1), (1, 2)})
        self.assertEqual(validate(plan).peak_link_load, 2)
        self.assertEqual(
            replay_plan(plan, [[10, 20, 30], [], []]).values, ((10, 20, 30),) * 3
        )

    def test_rejects_bad_header_and_missing_or_ambiguous_rows(self):
        cases = (
            ("", "header must contain GPU columns"),
            ("NIC0\nNIC0 X\n", "header must contain GPU columns"),
            ("GPU0 GPU0\n", "repeats a device column"),
            ("GPU0 Accelerator\n", "unknown topology matrix column"),
            ("GPU0 CPU Affinity CPU Affinity\n", "repeats CPU Affinity"),
            ("GPU0 GPU1\nGPU0 X NV1\n\nLegend:\n", "missing GPU rows: GPU1"),
            ("GPU0 GPU1\nGPU0 X NV1\nGPU0 X NV1\n", "repeats row 'GPU0'"),
            ("GPU0 GPU1\nGPU2 X NV1\n", "unexpected topology matrix row 'GPU2'"),
            ("GPU0 GPU1\nGPU0 X\n", "wrong number of fields"),
            ("GPU0 GPU1\nGPU0 X NV1 NV5\n", "wrong number of fields"),
            ("GPU0 GPU1\nGPU0 NV1 NV1\n", "diagonal for 'GPU0' must be X"),
        )
        for capture, error in cases:
            with (
                self.subTest(capture=capture),
                self.assertRaisesRegex(ValueError, error),
            ):
                parse_nvidia_smi_topology(capture)

    def test_does_not_invent_weights_for_invalid_connection_cells(self):
        for cell in ("NV", "NV0", "NV-1", "NV01", "N/A", "X", "UNKNOWN"):
            with (
                self.subTest(cell=cell),
                self.assertRaisesRegex(ValueError, "invalid connection"),
            ):
                parse_nvidia_smi_topology(f"GPU0 GPU1\nGPU0 X {cell}\nGPU1 SYS X\n")

    def test_does_not_mistake_affinity_for_a_missing_device_cell(self):
        capture = "GPU0 NIC0 CPU Affinity NUMA Affinity\nGPU0 X 0-15 0\n"
        with self.assertRaisesRegex(
            ValueError, "invalid connection '0-15' for GPU0->NIC0"
        ):
            parse_nvidia_smi_topology(capture)
        with self.assertRaisesRegex(ValueError, "capture must be text"):
            parse_nvidia_smi_topology(b"GPU0\nGPU0 X\n")
