import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from test_cli import command

from commscheduler import (
    Link,
    LinkPerformance,
    PerformanceProfile,
    Request,
    Topology,
    compile_plan,
    performance_profile_document,
    read_variant_deployment,
)
from commscheduler.io import plan_document


def _route_files(root):
    profiles, plans = {}, {}
    shared = (Link(0, 1), Link(0, 2))
    for name, relay, startup in (("normal", 1, 1), ("maintenance", 2, 5)):
        graph = Topology(4, (*shared, Link(relay, 3)))
        profile = PerformanceProfile(
            graph,
            tuple(
                LinkPerformance(
                    edge.source,
                    edge.target,
                    startup if edge.target == 3 else 0,
                    1_000_000_000,
                )
                for edge in graph.links
            ),
        )
        plan = compile_plan(graph, Request("broadcast", 1, 0))
        profiles[name] = root / f"{name}-profile.json"
        plans[name] = root / f"{name}-schedule.json"
        profiles[name].write_text(
            json.dumps(performance_profile_document(profile)), encoding="utf-8"
        )
        plans[name].write_text(json.dumps(plan_document(plan)), encoding="utf-8")
    return profiles, plans


def _portfolio_arguments(profiles, plans):
    flags = []
    for name, path in profiles.items():
        flags.extend(("--variant", name, path))
    for name, path in plans.items():
        flags.extend(("--candidate", f"route-{name}", path))
    return ("select-variant-portfolio", *flags, "--count", 2, "--element-bytes", 4)


class VariantDeploymentCLITests(unittest.TestCase):
    def test_selects_two_different_routes_when_no_single_schedule_can_cover_both(self):
        with TemporaryDirectory() as folder:
            profiles, plans = _route_files(Path(folder))
            args = _portfolio_arguments(profiles, plans)
            impossible = command(*args, "--max-plans", 1)
            self.assertEqual(impossible.returncode, 0, impossible.stderr)
            self.assertEqual(json.loads(impossible.stdout)["status"], "infeasible")
            invalid_export = command(*args, "--max-plans", 1, "--format", "deployment")
            self.assertEqual(invalid_export.returncode, 2)
            self.assertIn("portfolio is infeasible", invalid_export.stderr)

            feasible = command(*args, "--max-plans", 2)
            self.assertEqual(feasible.returncode, 0, feasible.stderr)
            result = json.loads(feasible.stdout)
            self.assertEqual(result["status"], "optimal")
            self.assertEqual(result["worst_duration_ns"], 21)
            self.assertEqual(
                result["assignments"],
                {
                    "maintenance": {
                        "candidate": "route-maintenance",
                        "duration_ns": 21,
                    },
                    "normal": {"candidate": "route-normal", "duration_ns": 17},
                },
            )
            self.assertIn(
                "1->3", result["candidates"]["route-normal"][0]["incompatible"]
            )
            frozen = command(*args, "--max-plans", 2, "--format", "deployment")
            self.assertEqual(frozen.returncode, 0, frozen.stderr)
            deployment = read_variant_deployment(json.loads(frozen.stdout))
            self.assertEqual((deployment.count, deployment.element_bytes), (2, 4))
            self.assertEqual(
                {item.name for item in deployment.plans},
                {"route-maintenance", "route-normal"},
            )

    def test_competing_candidate_names_and_stdin_are_rejected(self):
        base = (
            "select-variant-portfolio",
            "--count",
            2,
            "--element-bytes",
            4,
            "--max-plans",
            1,
        )
        duplicate = command(
            *base,
            "--variant",
            "normal",
            "profile.json",
            "--candidate",
            "same",
            "a.json",
            "--candidate",
            "same",
            "b.json",
        )
        self.assertEqual(duplicate.returncode, 2)
        self.assertIn("candidate names must be unique", duplicate.stderr)
        duplicate_input = command(
            *base, "--variant", "normal", "-", "--candidate", "plan", "-"
        )
        self.assertEqual(duplicate_input.returncode, 2)
        self.assertIn("only one input document", duplicate_input.stderr)
