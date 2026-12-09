import json
import subprocess
import sys
import unittest
from dataclasses import replace
from itertools import product
from pathlib import Path
from unittest.mock import patch

from test_exact_reduction import _reference_minimum

from commscheduler import (
    CapacityGroup,
    CollectiveBounds,
    CustomRequest,
    Link,
    Request,
    Slot,
    Topology,
    Transfer,
    certify_bounds,
    compile_pareto_frontier,
    compile_plan,
    stock_request,
    validate,
    validate_bounds,
)
from commscheduler.io import read_topology

_REPO = Path(__file__).resolve().parents[1]
_EXAMPLE = "examples/bounds-half-duplex-topology.json"


def _half_duplex():
    return read_topology(json.loads((_REPO / _EXAMPLE).read_text()))


def _search_cases():
    left, right, remote = Slot(0, 0), Slot(0, 1), Slot(1, 0)
    return (
        (Request("broadcast", 2, 0), ((1, 2), ()), ({1, 2}, {1, 2})),
        (Request("allgather", 1), ((1,), (2,)), ({1, 2}, {1, 2})),
        (Request("allreduce", 1), ((1,), (2,)), ({3}, {3})),
        (Request("reduce-scatter", 1), ((1, 2), (4, 8)), ({5}, {10})),
        (
            CustomRequest(
                (2, 1), ((), ((left,), (right,), (left, right), (left, remote)))
            ),
            ((1, 2), (4,)),
            (set(), {1, 2, 3, 5}),
        ),
    )


class CertifiedBoundTests(unittest.TestCase):
    def test_shared_capacity_limits_both_directions_and_cost_stays_separate(self):
        topology = _half_duplex()
        request = Request("allreduce", 2)
        bounds = certify_bounds(topology, request)
        validate_bounds(topology, request, bounds)
        self.assertEqual(
            (bounds.status, bounds.rounds, bounds.network_steps), ("complete", 4, 1)
        )
        self.assertEqual(bounds.path.rounds, 2)
        self.assertEqual(bounds.transfer_cost, 20)
        self.assertEqual(bounds.congestion.groups, ("fabric",))
        self.assertEqual(bounds.congestion.links, ())
        self.assertEqual(bounds.congestion.transfers, 4)
        self.assertEqual(bounds.cuts_examined, 1)
        independent = replace(topology, capacity_groups=())
        self.assertEqual(certify_bounds(independent, request).rounds, 2)

    def test_rank_counts_independent_overlapping_outputs_and_deduplicates_replicas(
        self,
    ):
        topology = Topology(3, (Link(0, 1), Link(1, 2)))
        left, right = Slot(0, 0), Slot(0, 1)
        request = CustomRequest(
            (2, 0, 0), ((), ((left,), (left, right)), ((right,), (left, right)))
        )
        result = certify_bounds(topology, request)
        validate_bounds(topology, request, result)
        self.assertEqual(result.congestion.transfers, 2)
        self.assertEqual(result.rounds, 3)
        self.assertEqual(result.transfer_cost, 2)

    def test_partly_searched_result_keeps_only_valid_bounds(self):
        topology = _half_duplex()
        request = Request("allreduce", 2)
        early = certify_bounds(topology, request, max_work_items=1)
        self.assertEqual(early, CollectiveBounds("incomplete"))
        validate_bounds(topology, request, early, max_work_items=1)
        path_only = certify_bounds(topology, request, max_work_items=45)
        self.assertEqual(
            (path_only.status, path_only.rounds, path_only.congestion),
            ("incomplete", 2, None),
        )
        validate_bounds(topology, request, path_only)
        with self.assertRaisesRegex(ValueError, "verification exhausted"):
            validate_bounds(topology, request, path_only, max_work_items=1)

    def test_unreachable_has_a_closed_directed_cut_and_has_no_numeric_bound(self):
        topology = Topology(3, (Link(1, 0), Link(0, 2)))
        request = Request("broadcast", 1, 0)
        result = certify_bounds(topology, request)
        self.assertEqual(
            (result.status, result.rounds, result.network_steps),
            ("unreachable", None, None),
        )
        self.assertIsNone(result.transfer_cost)
        self.assertEqual(result.congestion.side, (0, 2))
        self.assertEqual(result.congestion.outbound_outputs, (Slot(1, 0),))
        validate_bounds(topology, request, result)
        with self.assertRaisesRegex(ValueError, "zero-capacity cut"):
            validate_bounds(topology, request, replace(result, congestion=None))

    def test_local_reduction_needs_one_round_and_no_traffic(self):
        topology = Topology(2, ())
        request = CustomRequest((2, 0), (((Slot(0, 0), Slot(0, 1)),), ()))
        bounds = certify_bounds(topology, request)
        validate_bounds(topology, request, bounds)
        self.assertEqual(
            (bounds.rounds, bounds.network_steps, bounds.transfer_cost), (1, 0, 0)
        )
        singleton = certify_bounds(Topology(1, ()), Request("allgather", 2))
        self.assertEqual(singleton, CollectiveBounds("complete"))

    def test_verifier_rejects_altered_potentials_cut_rank_and_capacity(self):
        topology = _half_duplex()
        request = Request("allreduce", 2)
        bounds = certify_bounds(topology, request)
        cut, path = bounds.congestion, bounds.path
        cases = (
            (replace(bounds, path=replace(path, potentials=(2, 0))), "hop constraint"),
            (replace(bounds, path=replace(path, reduction_rounds=0)), "misstates"),
            (replace(bounds, congestion=replace(cut, side=(0, 0))), "proper set"),
            (
                replace(
                    bounds, congestion=replace(cut, outbound_outputs=(Slot(0, 0),))
                ),
                "wrong side",
            ),
            (
                replace(
                    bounds,
                    congestion=replace(
                        cut, outbound_outputs=cut.outbound_outputs[:1] * 2
                    ),
                ),
                "linearly independent",
            ),
            (
                replace(bounds, congestion=replace(cut, groups=("missing",))),
                "unknown capacity",
            ),
            (replace(bounds, congestion=replace(cut, groups=())), "capacity cover"),
            (
                replace(bounds, congestion=replace(cut, transfer_cost=21)),
                "transfer cost",
            ),
        )
        for candidate, error in cases:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                validate_bounds(topology, request, candidate)

    def test_cut_prunes_below_a_shared_capacity_lower_bound_without_solver(self):
        topology = _half_duplex()
        request = Request("allreduce", 2)
        with patch.dict("sys.modules", {"z3": None}):
            with self.assertRaisesRegex(
                ValueError, "cut capacity constraints require at least 4"
            ):
                compile_plan(topology, request, routing="exact", max_rounds=3)
            frontier = compile_pareto_frontier(
                topology, request, max_rounds=3, timeout_ms=1000
            )
            self.assertEqual(
                (frontier.complete, frontier.termination, frontier.points),
                (True, "round-bound", ()),
            )

    def test_certificates_never_exceed_exhaustive_small_schedules(self):
        for capacities in product(range(3), repeat=2):
            links = tuple(
                Link(rank, 1 - rank, capacity, 2 + rank)
                for rank, capacity in enumerate(capacities)
                if capacity
            )
            edges = tuple((link.source, link.target) for link in links)
            group_cases = ((), (CapacityGroup("shared", 1, edges),)) if edges else ((),)
            for groups in group_cases:
                topology = Topology(2, links, groups)
                for request, inputs, goals in _search_cases():
                    with self.subTest(
                        capacities=capacities, groups=groups, request=request
                    ):
                        minimum = _reference_minimum(topology, inputs, goals)
                        bounds = certify_bounds(topology, request)
                        validate_bounds(topology, request, bounds)
                        if minimum is None:
                            self.assertEqual(bounds.status, "unreachable")
                        else:
                            self.assertEqual(bounds.status, "complete")
                            self.assertLessEqual(bounds.rounds, minimum)
                            plan = compile_plan(topology, request)
                            link_cost = {
                                (link.source, link.target): link.cost
                                for link in topology.links
                            }
                            actual_cost = sum(
                                link_cost[op.source.rank, op.target.rank]
                                for round_ in plan.rounds
                                for op in round_
                                if isinstance(op, Transfer)
                            )
                            self.assertLessEqual(bounds.rounds, validate(plan).rounds)
                            self.assertLessEqual(bounds.transfer_cost, actual_cost)

    def test_every_three_rank_digraph_with_copy_and_reduction(self):
        edges = tuple(
            (source, target)
            for source, target in product(range(3), repeat=2)
            if source != target
        )
        fixtures = (
            (Request("allgather", 1), ({1, 2, 4},) * 3),
            (Request("allreduce", 1), ({7},) * 3),
            (stock_request("scan", 3), ({1}, {3}, {7})),
        )
        for present in product((False, True), repeat=len(edges)):
            links = tuple(
                Link(*edge) for edge, keep in zip(edges, present, strict=True) if keep
            )
            active_edges = tuple(
                (link.source, link.target)
                for link in links
                if link.source == 0 or link.target == 0
            )
            groups = (
                (CapacityGroup("rank-zero-port", 1, active_edges),)
                if active_edges
                else ()
            )
            topology = Topology(3, links, groups)
            for request, goals in fixtures:
                with self.subTest(present=present, request=request):
                    optimum = _reference_minimum(topology, ((1,), (2,), (4,)), goals)
                    bounds = certify_bounds(topology, request)
                    validate_bounds(topology, request, bounds)
                    if optimum is None:
                        self.assertEqual(bounds.status, "unreachable")
                    else:
                        self.assertEqual(bounds.status, "complete")
                        self.assertLessEqual(bounds.rounds, optimum)

    def test_cli_emits_a_certificate_and_distinguishes_budget_exhaustion(self):
        def run(*args, stdin=None):
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "commscheduler",
                    "bounds",
                    "--topology",
                    _EXAMPLE,
                    *args,
                ],
                cwd=_REPO,
                input=stdin,
                capture_output=True,
                text=True,
                check=True,
            )
            return json.loads(completed.stdout)

        collective = ("--collective", "allreduce", "--chunks", "2")
        result = run(*collective)
        self.assertEqual(
            (result["format"], result["rounds"], result["transfer_cost"]),
            ("commscheduler.bounds/v2", 4, 20),
        )
        limited = run(*collective, "--max-work-items", "1")
        self.assertEqual((limited["status"], limited["rounds"]), ("incomplete", 0))
        spec = {
            "format": "commscheduler.collective/v2",
            "input_counts": [1, 0],
            "output_sources": [[], [[[0, 0]]]],
        }
        custom = run("--spec", "-", stdin=json.dumps(spec))
        self.assertEqual(custom["network_steps"], 1)
