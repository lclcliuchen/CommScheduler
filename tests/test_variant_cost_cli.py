import json
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from test_cli import command

from commscheduler import (
    Link,
    LinkPerformance,
    PerformanceProfile,
    Request,
    Topology,
    compile_plan,
    exact,
    performance_profile_document,
    replay_plan,
)
from commscheduler.__main__ import main
from commscheduler.io import plan_document, read_plan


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
            self.assertEqual(estimates["format"], "commscheduler.variant-cost/v1")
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

    def test_proposes_routes_with_the_profiles_that_generated_them(self):
        with TemporaryDirectory() as folder:
            _, _, flags = _scenario(Path(folder))
            args = (
                "propose-variant-plans",
                "--collective",
                "broadcast",
                "--root",
                0,
                "--count",
                1,
                "--element-bytes",
                1,
                *flags,
            )
            proposed = command(*args)
            self.assertEqual(proposed.returncode, 0, proposed.stderr)
            document = json.loads(proposed.stdout)
            self.assertEqual(document["format"], "commscheduler.variant-route-candidates/v1")
            self.assertEqual(document["selected_index"], 1)
            slow, fast = document["candidates"]
            self.assertTrue(slow["from_common_topology"])
            self.assertEqual(slow["profile_names"], ["first"])
            self.assertEqual(slow["estimate"]["worst_duration_ns"], 101)
            self.assertFalse(fast["from_common_topology"])
            self.assertEqual(fast["profile_names"], ["second"])
            self.assertEqual(fast["estimate"]["worst_duration_ns"], 22)
            only_plan = command(*args, "--format", "schedule")
            self.assertEqual(only_plan.returncode, 0, only_plan.stderr)
            self.assertEqual(json.loads(only_plan.stdout), fast["plan"])


@unittest.skipUnless(find_spec("z3"), "z3-solver is an optional dependency")
class VariantCostSolveCLITests(unittest.TestCase):
    def test_proves_exact_duration_across_all_aligned_layouts(self):
        with TemporaryDirectory() as folder:
            _, _, flags = _scenario(Path(folder))
            args = (
                "solve-variant-cost",
                "--collective",
                "broadcast",
                "--root",
                0,
                "--chunks",
                3,
                1,
                "--count",
                1,
                "--element-bytes",
                1,
                "--max-rounds",
                2,
                "--timeout-ms",
                4000,
                *flags,
            )
            solved = command(*args)
            self.assertEqual(solved.returncode, 0, solved.stderr)
            report = json.loads(solved.stdout)
            self.assertEqual(report["format"], "commscheduler.variant-cost-synthesis/v1")
            self.assertEqual(report["status"], "optimal")
            self.assertEqual(
                (report["lower_bound_ns"], report["upper_bound_ns"]), (22, 22)
            )
            self.assertEqual(
                {row["chunks"]: row["status"] for row in report["proofs"]},
                {1: "optimal", 3: "unaligned"},
            )
            self.assertEqual(report["cost"]["by_variant"]["second"]["duration_ns"], 3)
            witness = command(*args, "--format", "schedule")
            self.assertEqual(witness.returncode, 0, witness.stderr)
            self.assertEqual(json.loads(witness.stdout), report["plan"])
            plan = read_plan(report["plan"])
            self.assertEqual(
                replay_plan(plan, ((41,), (), (), ())).values, ((41,),) * 4
            )

    def test_interrupted_search_keeps_the_verified_incumbent_in_the_report(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            topology, request, flags = _scenario(root)
            incumbent = compile_plan(topology, request)
            seed = _write_document(root / "seed.json", plan_document(incumbent))
            args = (
                "solve-variant-cost",
                "--collective",
                "broadcast",
                "--root",
                0,
                "--count",
                1,
                "--element-bytes",
                1,
                "--max-rounds",
                2,
                "--timeout-ms",
                4000,
                "--initial-plan",
                seed,
                *flags,
            )
            output = StringIO()
            with (
                patch.object(
                    exact._Encoding,
                    "_query",
                    side_effect=exact._ExactUnproved("timeout", "solver deadline"),
                ),
                redirect_stdout(output),
            ):
                main(list(map(str, args)))
            report = json.loads(output.getvalue())
            self.assertEqual(report["status"], "timeout")
            self.assertEqual(
                (report["lower_bound_ns"], report["upper_bound_ns"]), (0, 101)
            )
            self.assertEqual(report["detail"], "solver deadline")
            self.assertEqual(read_plan(report["plan"]), incumbent)
            self.assertEqual(report["proofs"][0]["upper_bound_ns"], 101)

            multiple = command(*args, "--chunks", 1, 2)
            self.assertEqual(multiple.returncode, 2)
            self.assertIn("single chunk layout", multiple.stderr)
