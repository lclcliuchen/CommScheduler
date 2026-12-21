import json
import subprocess
import sys
import unittest
from pathlib import Path

from commscheduler import CapacityGroup, Link, Topology, summarize_topology

ROOT = Path(__file__).resolve().parents[1]


def command(*args, stdin=None):
    return subprocess.run(
        [sys.executable, "-m", "commscheduler", *map(str, args)],
        cwd=ROOT,
        input=stdin,
        text=True,
        capture_output=True,
        check=False,
        timeout=10,
    )


class TopologySummaryTests(unittest.TestCase):
    def test_summarizes_links_degrees_and_groups(self):
        topology = Topology(
            4,
            (
                Link(0, 1, capacity=2, cost=3),
                Link(1, 0, capacity=1, cost=1),
                Link(1, 2, capacity=4, cost=2),
            ),
            (CapacityGroup("shared", 3, ((0, 1), (1, 2))),),
        )
        self.assertEqual(
            summarize_topology(topology),
            {
                "ranks": 4,
                "links": 3,
                "total_link_capacity": 7,
                "link_capacity": {
                    "minimum": 1,
                    "maximum": 4,
                    "by_value": [
                        {"value": 1, "links": 1},
                        {"value": 2, "links": 1},
                        {"value": 4, "links": 1},
                    ],
                },
                "link_cost": {
                    "minimum": 1,
                    "maximum": 3,
                    "by_value": [
                        {"value": 1, "links": 1},
                        {"value": 2, "links": 1},
                        {"value": 3, "links": 1},
                    ],
                },
                "out_degree": {
                    "minimum": 0,
                    "maximum": 2,
                    "by_rank": [1, 2, 0, 0],
                },
                "in_degree": {
                    "minimum": 0,
                    "maximum": 1,
                    "by_rank": [1, 1, 1, 0],
                },
                "isolated_ranks": [3],
                "capacity_groups": [
                    {"name": "shared", "capacity": 3, "links": 2}
                ],
            },
        )
        with self.assertRaises(TypeError):
            summarize_topology({})

    def test_cli_inspects_a_preset_topology_from_stdin(self):
        topology = command("topology", "line", "--ranks", 3)
        self.assertEqual(topology.returncode, 0, topology.stderr)
        inspected = command("inspect-topology", "-", stdin=topology.stdout)
        self.assertEqual(inspected.returncode, 0, inspected.stderr)
        self.assertEqual(
            json.loads(inspected.stdout),
            summarize_topology(Topology.preset("line", 3)),
        )


if __name__ == "__main__":
    unittest.main()
