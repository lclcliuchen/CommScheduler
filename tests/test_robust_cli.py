import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from test_cli import command

from msccl import CapacityGroup, Link, Topology, replay_plan
from msccl.io import read_plan, read_topology, topology_document


class RobustCLITests(unittest.TestCase):
    def test_intersect_compile_and_recheck_a_broadcast_on_the_original_fabrics(self):
        first = Topology(3, (Link(0, 1, 2), Link(0, 2, 2), Link(1, 2, 2)))
        second = Topology(
            3,
            (Link(0, 1), Link(1, 2), Link(2, 0)),
            (CapacityGroup("shared-port", 1, ((0, 1), (1, 2))),),
        )
        with TemporaryDirectory() as folder:
            source = Path(folder)
            left, right = source / "fast.json", source / "maintenance.json"
            for path, graph in ((left, first), (right, second)):
                path.write_text(json.dumps(topology_document(graph)), encoding="utf-8")
            flags = ("--variant", "fast", left, "--variant", "maintenance", right)
            intersected = command("intersect-topologies", *flags)
            self.assertEqual(intersected.returncode, 0, intersected.stderr)
            intersection = read_topology(json.loads(intersected.stdout))
            self.assertEqual(intersection.links, (Link(0, 1), Link(1, 2)))
            self.assertEqual(
                [group.capacity for group in intersection.capacity_groups], [1]
            )
            planned = command(
                "plan-variants",
                *flags,
                "--collective",
                "broadcast",
                "--chunks",
                2,
                "--root",
                0,
            )
            self.assertEqual(planned.returncode, 0, planned.stderr)
            plan = read_plan(json.loads(planned.stdout))
            self.assertEqual(len(plan.rounds), 4)
            self.assertEqual(
                replay_plan(plan, ((-17, 39), (), ())).values, ((-17, 39),) * 3
            )
            checked = command("check-variants", "-", *flags, stdin=planned.stdout)
            self.assertEqual(checked.returncode, 0, checked.stderr)
            reports = json.loads(checked.stdout)["by_variant"]
            self.assertEqual(
                {label: stats["rounds"] for label, stats in reports.items()},
                {"fast": 4, "maintenance": 4},
            )

            disconnected = topology_document(Topology(3, (Link(0, 1),)))
            right.write_text(json.dumps(disconnected), encoding="utf-8")
            rejected = command("check-variants", "-", *flags, stdin=planned.stdout)
            self.assertEqual(rejected.returncode, 2)
            self.assertIn("variant 'maintenance'", rejected.stderr)

    def test_variant_arguments_reject_duplicate_names_and_multiple_stdin_documents(
        self,
    ):
        duplicate = command(
            "intersect-topologies",
            "--variant",
            "alternating",
            "-",
            "--variant",
            "alternating",
            "-",
        )
        self.assertEqual(duplicate.returncode, 2)
        self.assertIn("variant names must be unique", duplicate.stderr)
        double_input = command("plan-variants", "--variant", "base", "-", "--spec", "-")
        self.assertEqual(double_input.returncode, 2)
        self.assertIn("only one input document", double_input.stderr)
