import json
import subprocess
import sys
import unittest
from collections import Counter
from importlib.util import find_spec
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from test_performance import _PROFILE, _REPO, _fixture

from commscheduler import (
    CustomRequest,
    LinkPerformance,
    PerformanceProfile,
    ReductionPerformance,
    Request,
    Slot,
    Topology,
    estimate_plan_cost,
    replay_plan,
    synthesize_plan_by_cost,
    validate,
)
from commscheduler.exact import _Encoding, _ExactUnproved
from commscheduler.io import read_plan


def exhaustive_broadcast_cost(profile, chunks, count, horizon):
    """Enumerate broadcast publications with an independent resource clock."""
    topology = profile.topology
    full = (1 << chunks) - 1
    chunk_bytes = count * 4 // chunks
    link_rates = {(link.source, link.target): link for link in profile.links}
    group_rates = {group.name: group for group in profile.groups}
    states = {(full,) + (0,) * (topology.ranks - 1): 0}
    for _ in range(horizon):
        following = states.copy()
        for present, earlier in states.items():
            possible = [
                (link.source, link.target, flag)
                for link in topology.links
                for flag in (1 << lane for lane in range(chunks))
                if present[link.source] & flag and not present[link.target] & flag
            ]
            for number in range(1, len(possible) + 1):
                for moves in combinations(possible, number):
                    if len({(dst, flag) for _, dst, flag in moves}) < number:
                        continue
                    loads = Counter((src, dst) for src, dst, _ in moves)
                    if any(
                        loads[link.source, link.target] > link.capacity
                        for link in topology.links
                    ):
                        continue
                    group_loads = {
                        group.name: sum(loads[edge] for edge in group.links)
                        for group in topology.capacity_groups
                    }
                    if any(
                        group_loads[group.name] > group.capacity
                        for group in topology.capacity_groups
                    ):
                        continue
                    state = list(present)
                    for _, target, flag in moves:
                        state[target] |= flag
                    service = []
                    for rates, traffic in (
                        (link_rates, loads),
                        (group_rates, group_loads),
                    ):
                        for key, volume in traffic.items():
                            if volume:
                                rate = rates[key]
                                numerator = volume * chunk_bytes * 1_000_000_000
                                service.append(
                                    rate.startup_ns
                                    + (numerator + rate.bytes_per_second - 1)
                                    // rate.bytes_per_second
                                )
                    end = earlier + profile.round_overhead_ns + max(service)
                    key = tuple(state)
                    following[key] = min(following.get(key, end), end)
        states = following
    return states.get((full,) * topology.ranks)


class TimedSynthesisOptionsTests(unittest.TestCase):
    def test_zero_round_local_request_and_proven_unreachability_need_no_solver(self):
        with patch.dict("sys.modules", {"z3": None}):
            local = PerformanceProfile(Topology(1, ()), ())
            result = synthesize_plan_by_cost(
                Request("allgather", 1),
                local,
                count=4,
                element_bytes=4,
                max_rounds=0,
                timeout_ms=1000,
            )
            self.assertEqual(
                (result.status, result.lower_bound_ns, result.cost.duration_ns),
                ("optimal", 0, 0),
            )
            self.assertEqual(result.plan.rounds, ())
            isolated = PerformanceProfile(Topology(2, ()), ())
            result = synthesize_plan_by_cost(
                Request("broadcast", 1, 0),
                isolated,
                count=4,
                element_bytes=4,
                max_rounds=4,
                timeout_ms=1000,
            )
            self.assertEqual(
                (result.status, result.proofs[0].status), ("infeasible", "unreachable")
            )
            self.assertIsNone(result.plan)

    def test_eligibility_and_unproved_budget_statuses(self):
        profile, shortcut, _ = _fixture()
        kwargs = {"count": 96, "element_bytes": 4, "max_rounds": 3, "timeout_ms": 1500}
        with self.assertRaisesRegex(ValueError, "no requested chunk count"):
            synthesize_plan_by_cost(
                shortcut.request, profile, chunk_counts=(5, 7), **kwargs
            )
        with self.assertRaisesRegex(ValueError, "at least one chunk count"):
            synthesize_plan_by_cost(
                shortcut.request, profile, chunk_counts=(), **kwargs
            )
        with self.assertRaisesRegex(ValueError, "collectives with reductions"):
            synthesize_plan_by_cost(Request("allreduce", 1), profile, **kwargs)
        with patch("commscheduler.exact._MAX_MODEL_TERMS", 30):
            limited = synthesize_plan_by_cost(shortcut.request, profile, **kwargs)
        self.assertEqual(
            (limited.status, limited.proofs[0].status), ("incomplete", "model-limit")
        )
        spent = synthesize_plan_by_cost(
            shortcut.request, profile, max_work_items=20, **kwargs
        )
        self.assertEqual(
            (spent.status, spent.proofs[0].status), ("incomplete", "work-limit")
        )
        self.assertEqual((spent.lower_bound_ns, spent.plan), (0, None))


@unittest.skipUnless(find_spec("z3"), "cost synthesis requires z3-solver")
class TimedSynthesisTests(unittest.TestCase):
    def test_mixes_direct_and_relay_routes_to_beat_existing_candidates(self):
        profile, shortcut, relay = _fixture()
        for count, optimum, winning_chunks, winning_rounds in (
            (96, 1384, 1, 1),
            (600, 3200, 3, 2),
            (1200, 4400, 3, 2),
        ):
            with self.subTest(count=count):
                result = synthesize_plan_by_cost(
                    shortcut.request,
                    profile,
                    count=count,
                    chunk_counts=(3, 1, 2, 3, 7),
                    element_bytes=4,
                    max_rounds=2,
                    timeout_ms=2000,
                )
                self.assertEqual(
                    (result.status, result.lower_bound_ns, result.cost.duration_ns),
                    ("optimal", optimum, optimum),
                )
                self.assertEqual(
                    (result.plan.request.chunks, validate(result.plan).rounds),
                    (winning_chunks, winning_rounds),
                )
                brute = {
                    chunks: exhaustive_broadcast_cost(profile, chunks, count, 2)
                    for chunks in (1, 2, 3)
                }
                self.assertEqual(
                    {
                        proof.chunks: proof.upper_bound_ns
                        for proof in result.proofs
                        if proof.status == "optimal"
                    },
                    brute,
                )
                self.assertEqual(result.proofs[3].status, "unaligned")
                root = tuple(11 + i for i in range(winning_chunks))
                self.assertEqual(
                    replay_plan(result.plan, (root, (), ())).values, (root,) * 3
                )
                reference = min(
                    estimate_plan_cost(
                        plan, profile, count=count, element_bytes=4
                    ).duration_ns
                    for plan in (shortcut, relay)
                )
                self.assertLessEqual(optimum, reference)
                if winning_rounds == 2:
                    self.assertEqual(reference - optimum, 200 if count == 600 else 400)

    def test_reduction_service_depends_on_actual_operands_and_shared_partials(self):
        profile = PerformanceProfile(
            Topology(1, ()), (), reduction=ReductionPerformance(7, 500_000_000)
        )
        a, b, c, d = (Slot(0, i) for i in range(4))
        request = CustomRequest((4,), (((a, b, c), (b, c, d)),))
        tiny = synthesize_plan_by_cost(
            request,
            profile,
            elements_per_chunk=1,
            element_bytes=4,
            max_rounds=3,
            timeout_ms=1000,
        )
        large = synthesize_plan_by_cost(
            request,
            profile,
            elements_per_chunk=8,
            element_bytes=4,
            max_rounds=3,
            timeout_ms=1000,
        )
        self.assertEqual(
            (
                tiny.status,
                tiny.cost.duration_ns,
                tiny.cost.scalar_additions,
                len(tiny.plan.rounds),
            ),
            ("optimal", 15, 4, 1),
        )
        self.assertEqual(
            (
                large.status,
                large.cost.duration_ns,
                large.cost.scalar_additions,
                len(large.plan.rounds),
            ),
            ("optimal", 62, 24, 2),
        )
        self.assertEqual(replay_plan(large.plan, ((2, 7, -1, 5),)).values, ((8, 11),))

    def test_fractional_link_service_uses_the_estimator_ceiling(self):
        topology = Topology.preset("line", 2)
        profile = PerformanceProfile(
            topology,
            tuple(
                LinkPerformance(link.source, link.target, 5, 3_000_000_000)
                for link in topology.links
            ),
            round_overhead_ns=2,
        )
        result = synthesize_plan_by_cost(
            Request("broadcast", 1, 0),
            profile,
            count=1,
            element_bytes=1,
            max_rounds=3,
            timeout_ms=1000,
        )
        self.assertEqual(
            (result.status, result.lower_bound_ns, result.cost.duration_ns),
            ("optimal", 8, 8),
        )
        self.assertEqual(result.cost.rounds[0].resources[0].duration_ns, 6)

    def test_unknown_threshold_returns_a_valid_incumbent_and_unproved_interval(self):
        profile, shortcut, _ = _fixture()
        original = _Encoding._query

        def interrupted(encoding, flags, description):
            if "ns cost cap" in description:
                raise _ExactUnproved(
                    "solver-unknown", "injected interrupted cost check"
                )
            return original(encoding, flags, description)

        with patch.object(_Encoding, "_query", interrupted):
            result = synthesize_plan_by_cost(
                shortcut.request,
                profile,
                count=1200,
                element_bytes=4,
                max_rounds=2,
                timeout_ms=1500,
            )
        self.assertEqual(
            (result.status, result.lower_bound_ns, result.proofs[0].status),
            ("incomplete", 0, "solver-unknown"),
        )
        self.assertEqual(result.proofs[0].upper_bound_ns, result.cost.duration_ns)
        self.assertEqual(replay_plan(result.plan, ((8,), (), ())).values, ((8,),) * 3)

    def test_cli_synthesizes_a_plan_and_keeps_prior_output_on_infeasibility(self):
        common = [
            sys.executable,
            "-m",
            "commscheduler",
            "solve-cost",
            "--profile",
            _PROFILE,
            "--collective",
            "broadcast",
            "--root",
            "0",
            "--chunks",
            "1",
            "3",
            "--count",
            "1200",
            "--element-bytes",
            "4",
            "--timeout-ms",
            "2000",
        ]
        report = subprocess.run(
            [*common, "--max-rounds", "2"],
            cwd=_REPO,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        report_document = json.loads(report.stdout)
        self.assertEqual(
            (
                report_document["format"],
                report_document["status"],
                report_document["lower_bound_ns"],
            ),
            ("commscheduler.cost-synthesis/v2", "optimal", 4400),
        )
        with TemporaryDirectory() as temp:
            target = Path(temp) / "winner.json"
            subprocess.run(
                [*common, "--max-rounds", "2", "--format", "schedule", "-o", target],
                cwd=_REPO,
                check=True,
                timeout=10,
            )
            retained = target.read_bytes()
            self.assertEqual(
                read_plan(json.loads(retained)), read_plan(report_document["plan"])
            )
            failed = subprocess.run(
                [*common, "--max-rounds", "0", "--format", "schedule", "-o", target],
                cwd=_REPO,
                text=True,
                capture_output=True,
                check=False,
                timeout=10,
            )
            self.assertEqual(failed.returncode, 2)
            self.assertIn("cost synthesis is infeasible", failed.stderr)
            self.assertEqual(target.read_bytes(), retained)
