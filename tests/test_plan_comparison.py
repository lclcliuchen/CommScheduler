import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from commscheduler import Request, Topology, compare_plans, compile_plan
from commscheduler.io import plan_document

ROOT = Path(__file__).resolve().parents[1]


class PlanComparisonTests(unittest.TestCase):
    def test_identical_plans_report_matching_structure(self):
        plan = compile_plan(
            Topology.preset("ring", 3), Request("allreduce", 2)
        )
        report = compare_plans(plan, plan)
        self.assertTrue(report["identical"])
        self.assertFalse(report["topology_changed"])
        self.assertFalse(report["request_changed"])
        self.assertFalse(report["outputs_changed"])
        self.assertEqual(
            report["rounds"],
            {
                "baseline": len(plan.rounds),
                "candidate": len(plan.rounds),
                "changed": 0,
                "first_difference": None,
            },
        )
        self.assertEqual(report["baseline"], report["candidate"])
        self.assertGreater(report["baseline"]["transfers"], 0)

    def test_changed_request_reports_differences(self):
        topology = Topology.preset("ring", 3)
        before = compile_plan(topology, Request("allreduce", 2))
        after = compile_plan(topology, Request("allgather", 2))
        report = compare_plans(before, after)
        self.assertFalse(report["identical"])
        self.assertFalse(report["topology_changed"])
        self.assertTrue(report["request_changed"])
        self.assertIsNotNone(report["rounds"]["first_difference"])

    def test_comparison_requires_plan_instances(self):
        plan = compile_plan(
            Topology.preset("ring", 3), Request("allreduce", 1)
        )
        with self.assertRaisesRegex(TypeError, "Plan instances"):
            compare_plans(plan, None)

    def test_cli_compares_plan_files(self):
        before = compile_plan(
            Topology.preset("line", 3), Request("allgather", 1)
        )
        after = compile_plan(
            Topology.preset("complete", 3), Request("allgather", 1)
        )
        with TemporaryDirectory() as temporary:
            work = Path(temporary)
            baseline_path = work / "baseline.json"
            candidate_path = work / "candidate.json"
            baseline_path.write_text(
                json.dumps(plan_document(before)), encoding="utf-8"
            )
            candidate_path.write_text(
                json.dumps(plan_document(after)), encoding="utf-8"
            )
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "commscheduler",
                    "compare-plans",
                    str(baseline_path),
                    str(candidate_path),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        report = json.loads(completed.stdout)
        self.assertFalse(report["identical"])
        self.assertTrue(report["topology_changed"])
