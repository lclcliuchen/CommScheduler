import json
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from commscheduler import (
    CustomRequest,
    LinkPerformance,
    PerformanceProfile,
    ReductionPerformance,
    Request,
    Slot,
    Topology,
    compile_plan,
    estimate_plan_cost,
    read_performance_profile,
    replay_plan,
    select_plan_by_cost,
    validate,
)
from commscheduler.io import read_plan

_REPO = Path(__file__).resolve().parents[1]
_PROFILE = "examples/performance-broadcast-profile.json"
_SHORTCUT = "examples/performance-shortcut.json"
_RELAY = "examples/performance-relay.json"


def _json(file):
    return json.loads((_REPO / file).read_text())


def _fixture():
    return (
        read_performance_profile(_json(_PROFILE)),
        read_plan(_json(_SHORTCUT)),
        read_plan(_json(_RELAY)),
    )


class PerformanceTests(unittest.TestCase):
    def test_shortest_round_plan_loses_for_large_messages_and_ties_are_stable(self):
        profile, shortcut, relay = _fixture()
        self.assertEqual((validate(shortcut).rounds, validate(relay).rounds), (1, 2))
        for count, requested in (
            (96, (1384, 2224, 0)),
            (600, (3400, 3400, 0)),
            (1200, (5800, 4800, 1)),
        ):
            with self.subTest(count=count):
                result = select_plan_by_cost(
                    (shortcut, relay), profile, count=count, element_bytes=4
                )
                first, second = [entry.cost for entry in result.candidates]
                self.assertEqual(
                    (first.duration_ns, second.duration_ns, result.selected_index),
                    requested,
                )
                self.assertEqual(result.plan, (shortcut, relay)[requested[2]])
                self.assertEqual(first.input_bytes, second.input_bytes)
                self.assertEqual(first.output_bytes, second.output_bytes)
                self.assertEqual(
                    (first.wire_bytes, second.wire_bytes), (count * 8,) * 2
                )
        reverse = select_plan_by_cost(
            (relay, shortcut), profile, count=600, element_bytes=4
        )
        self.assertEqual(reverse.plan, relay)

    def test_per_round_report_charges_group_bytes_and_dependency_barriers(self):
        profile, _, relay = _fixture()
        cost = estimate_plan_cost(relay, profile, count=1200, element_bytes=4)
        self.assertEqual((cost.elements_per_chunk, cost.chunk_bytes), (400, 1600))
        self.assertEqual(
            [(step.start_ns, step.duration_ns) for step in cost.rounds],
            [(0, 2600), (2600, 2200)],
        )
        self.assertEqual(
            [
                (rate.kind, rate.resource, rate.work, rate.unit, rate.duration_ns)
                for rate in cost.rounds[0].resources
            ],
            [
                ("link", "0->1", 4800, "bytes", 2200),
                ("group", "root-out", 4800, "bytes", 2600),
            ],
        )
        self.assertEqual(
            [(rate.resource, rate.duration_ns) for rate in cost.rounds[1].resources],
            [("1->2", 2200)],
        )

    def test_aligned_candidate_selection_validates_even_skipped_schedules(self):
        profile, shortcut, relay = _fixture()
        result = select_plan_by_cost(
            (shortcut, relay), profile, count=100, element_bytes=4
        )
        self.assertEqual(result.selected_index, 0)
        self.assertIn("does not divide evenly", result.candidates[1].incompatible)
        with self.assertRaisesRegex(ValueError, "divide evenly"):
            estimate_plan_cost(relay, profile, count=100, element_bytes=4)
        empty = select_plan_by_cost((relay,), profile, count=100, element_bytes=4)
        self.assertIsNone(empty.selected_index)
        self.assertIsNone(empty.plan)
        with self.assertRaisesRegex(ValueError, "unavailable slot"):
            select_plan_by_cost(
                (shortcut, replace(relay, rounds=())),
                profile,
                count=100,
                element_bytes=4,
            )
        with self.assertRaisesRegex(ValueError, "at least one candidate"):
            select_plan_by_cost((), profile, count=100, element_bytes=4)

    def test_builtin_call_count_scales_per_peer_alltoall_buffers(self):
        topology = Topology.preset("complete", 2)
        plan = compile_plan(topology, Request("alltoall", 2))
        profile = PerformanceProfile(
            topology,
            tuple(
                LinkPerformance(link.source, link.target, 0, 3_000_000_000)
                for link in topology.links
            ),
        )
        cost = estimate_plan_cost(plan, profile, count=100, element_bytes=8)
        self.assertEqual((cost.elements_per_chunk, cost.chunk_bytes), (50, 400))
        self.assertEqual(cost.input_bytes, (1600, 1600))
        self.assertEqual(cost.output_bytes, (1600, 1600))
        self.assertEqual(cost.wire_bytes, 1600)
        self.assertEqual(cost.duration_ns, 2 * 134)

    def test_custom_reduction_amount_and_empty_round_overhead(self):
        topology = Topology(1, ())
        request = CustomRequest((3,), (((Slot(0, 0), Slot(0, 1), Slot(0, 2)),),))
        raw = compile_plan(topology, request)
        plan = replace(raw, rounds=((), *raw.rounds))
        profile = PerformanceProfile(
            topology,
            (),
            reduction=ReductionPerformance(7, 500_000_000),
            round_overhead_ns=3,
        )
        cost = estimate_plan_cost(plan, profile, elements_per_chunk=5, element_bytes=4)
        self.assertEqual(replay_plan(plan, [[2, 3, 5]]).values, ((10,),))
        self.assertEqual(
            (cost.duration_ns, cost.scalar_additions, cost.wire_bytes), (33, 10, 0)
        )
        self.assertEqual(
            [(step.start_ns, step.duration_ns) for step in cost.rounds],
            [(0, 3), (3, 30)],
        )
        self.assertEqual(cost.input_bytes, (60,))
        self.assertEqual(cost.output_bytes, (20,))
        self.assertEqual(
            (cost.rounds[1].resources[0].kind, cost.rounds[1].resources[0].unit),
            ("reduction", "additions"),
        )
        with self.assertRaisesRegex(ValueError, "reduction performance"):
            estimate_plan_cost(
                plan,
                replace(profile, reduction=None),
                elements_per_chunk=5,
                element_bytes=4,
            )
        with self.assertRaisesRegex(ValueError, "requires elements_per_chunk"):
            estimate_plan_cost(plan, profile, count=5, element_bytes=4)

    def test_rejects_wrong_physical_profiles_and_units(self):
        profile, shortcut, relay = _fixture()
        document = _json(_PROFILE)
        with self.assertRaisesRegex(ValueError, "capacity group exactly once"):
            read_performance_profile(document | {"groups": []})
        with self.assertRaisesRegex(ValueError, "directed topology link exactly once"):
            read_performance_profile(document | {"links": document["links"][1:]})
        with self.assertRaisesRegex(ValueError, "bytes_per_second"):
            read_performance_profile(
                document | {"links": [document["links"][0] | {"bytes_per_second": 1.5}]}
            )
        with self.assertRaisesRegex(ValueError, "startup_ns"):
            LinkPerformance(0, 1, -1, 1000)
        same_edges = replace(shortcut.topology, capacity_groups=())
        with self.assertRaisesRegex(ValueError, "topology does not match"):
            estimate_plan_cost(
                replace(shortcut, topology=same_edges),
                profile,
                count=1,
                element_bytes=4,
            )
        with self.assertRaisesRegex(ValueError, "same collective contract"):
            select_plan_by_cost(
                (shortcut, replace(relay, request=Request("broadcast", 3, 1))),
                profile,
                count=3,
                element_bytes=4,
            )
        with self.assertRaisesRegex(ValueError, "signed 64-bit range"):
            estimate_plan_cost(shortcut, profile, count=1 << 62, element_bytes=4)
        with self.assertRaisesRegex(ValueError, "element_bytes"):
            estimate_plan_cost(shortcut, profile, count=2, element_bytes=3)
        with self.assertRaisesRegex(ValueError, "budget"):
            select_plan_by_cost(
                (shortcut, relay), profile, count=3, element_bytes=4, max_work_items=1
            )

    def test_profile_schema_and_analysis_inputs_are_checked_at_the_api_boundary(self):
        profile, shortcut, _ = _fixture()
        document = _json(_PROFILE)
        with self.assertRaisesRegex(ValueError, "expected performance profile format"):
            read_performance_profile(document | {"format": "unknown/v1"})
        with self.assertRaisesRegex(ValueError, "capacity-group name"):
            read_performance_profile(
                document | {"groups": [document["groups"][0] | {"name": ""}]}
            )
        with self.assertRaisesRegex(ValueError, "signed 64-bit range"):
            LinkPerformance(0, 1, 0, 1 << 63)
        with self.assertRaisesRegex(TypeError, "profile requires a Topology"):
            PerformanceProfile(None, ())
        with self.assertRaisesRegex(TypeError, "LinkPerformance and GroupPerformance"):
            replace(profile, links=(None,))
        with self.assertRaisesRegex(TypeError, "profile reduction must be"):
            replace(profile, reduction=profile.links[0])
        reduction = read_performance_profile(
            document | {"reduction": {"startup_ns": 12, "additions_per_second": 500}}
        )
        self.assertEqual(reduction.reduction, ReductionPerformance(12, 500))
        with self.assertRaisesRegex(ValueError, "requires a call count"):
            estimate_plan_cost(shortcut, profile, elements_per_chunk=1, element_bytes=4)
        with self.assertRaisesRegex(TypeError, "requires a PerformanceProfile"):
            estimate_plan_cost(shortcut, None, count=1, element_bytes=4)
        with self.assertRaisesRegex(TypeError, "analysis requires Plan records"):
            estimate_plan_cost(None, profile, count=1, element_bytes=4)
        with self.assertRaisesRegex(TypeError, "selection requires Plan records"):
            select_plan_by_cost((None,), profile, count=1, element_bytes=4)

    def test_cli_estimate_selection_and_atomic_output(self):
        def run(command, *arguments, check=True):
            return subprocess.run(
                [sys.executable, "-m", "commscheduler", command, *arguments],
                cwd=_REPO,
                check=check,
                text=True,
                capture_output=True,
                timeout=10,
            )

        options = ("--profile", _PROFILE, "--element-bytes", "4")
        estimate = json.loads(
            run("estimate-cost", _RELAY, *options, "--count", "1200").stdout
        )
        self.assertEqual(
            (estimate["format"], estimate["duration_ns"]), ("commscheduler.plan-cost/v2", 4800)
        )
        selection = json.loads(
            run("select-plan", _SHORTCUT, _RELAY, *options, "--count", "96").stdout
        )
        self.assertEqual(
            (selection["format"], selection["selected_index"]),
            ("commscheduler.cost-selection/v2", 0),
        )
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "winner.json"
            run(
                "select-plan",
                _SHORTCUT,
                _RELAY,
                *options,
                "--count",
                "1200",
                "--format",
                "schedule",
                "-o",
                str(output),
            )
            previous = output.read_bytes()
            self.assertEqual(read_plan(json.loads(previous)), _fixture()[2])
            rejected = run(
                "select-plan",
                _RELAY,
                *options,
                "--count",
                "100",
                "--format",
                "schedule",
                "-o",
                str(output),
                check=False,
            )
            self.assertEqual(rejected.returncode, 2)
            self.assertIn("no candidate plan is aligned", rejected.stderr)
            self.assertEqual(output.read_bytes(), previous)
