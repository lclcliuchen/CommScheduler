import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from test_cli import command

from commscheduler import (
    RankGroup,
    Request,
    Topology,
    Transfer,
    compile_hierarchical_plan,
    numa_rank_groups,
    read_hierarchy,
    replay_plan,
)
from commscheduler.topology_import import ImportedNvidiaTopology, parse_nvidia_smi_topology

_CAPTURE = Path(__file__).resolve().parents[1] / "examples/numa-dual-socket.txt"


class NumaAffinityTests(unittest.TestCase):
    def setUp(self):
        self.imported = parse_nvidia_smi_topology(_CAPTURE.read_text(encoding="utf-8"))

    def test_groups_use_memory_node_and_find_a_local_low_cost_leader(self):
        self.assertEqual(
            numa_rank_groups(self.imported),
            (RankGroup(2, (0, 2, 4)), RankGroup(1, (1, 3))),
        )
        selected = self.imported.select_devices(("GPU2", "GPU7", "GPU0", "GPU5"))
        self.assertEqual(
            numa_rank_groups(selected),
            (RankGroup(0, (0, 2)), RankGroup(1, (1, 3))),
        )

    def test_explicit_leaders_control_cross_numa_transfers_in_the_hierarchy(self):
        groups = numa_rank_groups(self.imported, leaders=("GPU2", "GPU7"))
        self.assertEqual(groups, (RankGroup(4, (0, 2, 4)), RankGroup(3, (1, 3))))
        plan = compile_hierarchical_plan(
            self.imported.topology, Request("allreduce", 2), groups
        )
        sides = {rank: group.leader for group in groups for rank in group.members}
        cross = [
            (op.source.rank, op.target.rank)
            for row in plan.rounds
            for op in row
            if isinstance(op, Transfer)
            and sides[op.source.rank] != sides[op.target.rank]
        ]
        self.assertEqual(sorted(cross), [(3, 4), (3, 4), (4, 3), (4, 3)])
        numbers = tuple((100 * rank, 100 * rank + 1) for rank in range(5))
        self.assertEqual(replay_plan(plan, numbers).values, ((1000, 1005),) * 5)

    def test_rejects_unknown_or_duplicate_leaders_and_ambiguous_node_affinity(self):
        for leaders, error, wording in (
            ("GPU0", TypeError, "sequence of GPU labels"),
            (("GPU100",), ValueError, "unknown NUMA leader"),
            (("GPU0", "GPU2"), ValueError, "has multiple selected leaders"),
        ):
            with self.subTest(leaders=leaders), self.assertRaisesRegex(error, wording):
                numa_rank_groups(self.imported, leaders=leaders)
        with self.assertRaisesRegex(TypeError, "ImportedNvidiaTopology"):
            numa_rank_groups(self.imported.topology)
        with self.assertRaisesRegex(ValueError, "affinity records"):
            numa_rank_groups(ImportedNvidiaTopology(Topology(1, ()), ("GPU0",)))
        invalid = replace(
            self.imported,
            affinities=(
                replace(self.imported.affinities[0], numa_affinity="4-9"),
                *self.imported.affinities[1:],
            ),
        )
        with self.assertRaisesRegex(ValueError, "GPU8.*one memory NUMA node"):
            numa_rank_groups(invalid)

    def test_candidate_must_reach_its_members_without_leaving_the_group(self):
        mostly_known = self.imported.select_devices(("GPU8", "GPU5", "GPU0"))
        # The only path from GPU8 to GPU0 crosses a separate memory node.
        disconnected = replace(mostly_known, topology=Topology.preset("line", 3))
        with self.assertRaisesRegex(ValueError, "NUMA node 4 needs a leader"):
            numa_rank_groups(disconnected)

    def test_cli_reports_physical_affinity_and_materializes_hierarchy_for_planning(
        self,
    ):
        flags = (
            "import-topology",
            _CAPTURE,
            "--devices",
            "GPU2",
            "GPU7",
            "GPU0",
            "GPU5",
        )
        ranks = command(*flags, "--format", "ranks")
        self.assertEqual(ranks.returncode, 0, ranks.stderr)
        self.assertEqual(
            json.loads(ranks.stdout)[0],
            {
                "rank": 0,
                "device": "GPU2",
                "cpu_affinity": "0-15",
                "numa_affinity": "4",
                "gpu_numa_id": "70",
            },
        )
        with TemporaryDirectory() as folder:
            topology = Path(folder) / "graph.json"
            graph = command(*flags, "-o", topology)
            self.assertEqual(graph.returncode, 0, graph.stderr)
            exported = command(*flags, "--format", "hierarchy", "--leader", "GPU0")
            self.assertEqual(exported.returncode, 0, exported.stderr)
            self.assertEqual(
                read_hierarchy(json.loads(exported.stdout)),
                (RankGroup(2, (0, 2)), RankGroup(1, (1, 3))),
            )
            plan = command(
                "plan-hierarchical",
                "allreduce",
                "--topology",
                topology,
                "--hierarchy",
                "-",
                stdin=exported.stdout,
            )
            self.assertEqual(plan.returncode, 0, plan.stderr)
            self.assertEqual(len(json.loads(plan.stdout)["outputs"]), 4)
            rejected = command(*flags, "--leader", "GPU0")
            self.assertEqual(rejected.returncode, 2, rejected.stderr)
            self.assertIn("--leader requires --format hierarchy", rejected.stderr)
