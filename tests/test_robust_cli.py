import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from test_cli import command

from commscheduler import (
    CapacityGroup,
    Link,
    Request,
    Topology,
    certify_variant_bounds,
    replay_plan,
)
from commscheduler.io import read_plan, read_topology, topology_document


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
            explanation = command("inspect-variants", *flags)
            self.assertEqual(explanation.returncode, 0, explanation.stderr)
            report = json.loads(explanation.stdout)
            self.assertEqual(report["format"], "commscheduler.topology-variant-report/v1")
            self.assertEqual(report["topology"], json.loads(intersected.stdout))
            self.assertEqual(
                report["missing_links"],
                [
                    {"edge": [0, 2], "missing_from": ["maintenance"]},
                    {"edge": [2, 0], "missing_from": ["fast"]},
                ],
            )
            self.assertEqual(
                report["link_limits"][0]["capacity_variants"], ["maintenance"]
            )
            self.assertEqual(
                report["group_limits"][0]["limiting_groups"],
                [{"variant": "maintenance", "group": "shared-port"}],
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
            proof = command(
                "bounds-variants",
                *flags,
                "--collective",
                "broadcast",
                "--chunks",
                2,
                "--root",
                0,
            )
            self.assertEqual(proof.returncode, 0, proof.stderr)
            bounds = json.loads(proof.stdout)
            reference = certify_variant_bounds(
                {"fast": first, "maintenance": second}, Request("broadcast", 2, root=0)
            )
            self.assertEqual(bounds["format"], "commscheduler.variant-bounds/v1")
            self.assertEqual(bounds["common"]["rounds"], reference.common.rounds)
            self.assertEqual(
                {key: value["rounds"] for key, value in bounds["by_variant"].items()},
                {key: value.rounds for key, value in reference.by_variant},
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
