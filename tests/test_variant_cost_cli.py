import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from test_cli import command

from msccl import (
    Link,
    LinkPerformance,
    PerformanceProfile,
    Request,
    Topology,
    compile_plan,
    performance_profile_document,
    replay_plan,
)
from msccl.io import plan_document, read_plan


def _write_document(path, document):
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _scenario(root):
    topology = Topology(4, (Link(0, 1), Link(0, 2), Link(1, 3), Link(2, 3)))
    request = Request("broadcast", 1, root=0)
    flags = []
    for name, startups in (("first", (0, 0, 0, 20)), ("second", (0, 0, 99, 1))):
        rates = tuple(
            LinkPerformance(link.source, link.target, latency, 1_000_000_000)
            for link, latency in zip(topology.links, startups, strict=True)
        )
        profile = PerformanceProfile(topology, rates)
        path = _write_document(
            root / f"{name}.json", performance_profile_document(profile)
        )
        flags.extend(("--variant", name, path))
    return topology, request, flags


class VariantCostCLITests(unittest.TestCase):
    def test_prices_and_selects_a_verified_worst_fabric_plan(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            graph, request, flags = _scenario(root)
            old = compile_plan(graph, request)
            weighted = replace(
                graph,
                links=tuple(
                    replace(link, cost=100) if link.source == 1 else link
                    for link in graph.links
                ),
            )
            good = compile_plan(weighted, request)
            unreachable_direct = compile_plan(
                replace(graph, links=(*graph.links, Link(0, 3))), request
            )
            initial = _write_document(root / "initial.json", plan_document(old))
            candidate = _write_document(root / "candidate.json", plan_document(good))
            incompatible = _write_document(
                root / "absent-link.json", plan_document(unreachable_direct)
            )
            size = ("--count", 1, "--element-bytes", 1)
            cost = command("estimate-variant-cost", candidate, *flags, *size)
            self.assertEqual(cost.returncode, 0, cost.stderr)
            estimates = json.loads(cost.stdout)
            self.assertEqual(estimates["format"], "msccl.variant-cost/v1")
            self.assertEqual(estimates["worst_duration_ns"], 22)
            self.assertEqual(estimates["limiting_variants"], ["first"])
            self.assertEqual(estimates["by_variant"]["second"]["duration_ns"], 3)

            choices = (
                "select-variant-plan",
                incompatible,
                initial,
                candidate,
                candidate,
                *flags,
                *size,
            )
            ranking = command(*choices)
            self.assertEqual(ranking.returncode, 0, ranking.stderr)
            report = json.loads(ranking.stdout)
            self.assertEqual(report["selected_index"], 2)
            self.assertIn("variant 'first'", report["candidates"][0]["incompatible"])
            self.assertIsNone(report["candidates"][0]["estimate"])
            self.assertEqual(
                report["candidates"][1]["estimate"]["worst_duration_ns"], 101
            )
            schedule = command(*choices, "--format", "schedule")
            self.assertEqual(schedule.returncode, 0, schedule.stderr)
            plan = read_plan(json.loads(schedule.stdout))
            self.assertEqual(plan, good)
            self.assertEqual(
                replay_plan(plan, ((41,), (), (), ())).values, ((41,),) * 4
            )
            missing = command(
                "select-variant-plan",
                incompatible,
                *flags,
                *size,
                "--format",
                "schedule",
            )
            self.assertEqual(missing.returncode, 2)
            self.assertIn("compatible with every fabric", missing.stderr)

    def test_rejects_two_inputs_on_standard_input_and_duplicate_names(self):
        size = ("--count", 1, "--element-bytes", 1)
        concurrent = command(
            "estimate-variant-cost", "-", "--variant", "first", "-", *size
        )
        self.assertEqual(concurrent.returncode, 2)
        self.assertIn("only one input document", concurrent.stderr)
        duplicate = command(
            "estimate-variant-cost",
            "unused.json",
            "--variant",
            "first",
            "one.json",
            "--variant",
            "first",
            "two.json",
            *size,
        )
        self.assertEqual(duplicate.returncode, 2)
        self.assertIn("variant names must be unique", duplicate.stderr)
