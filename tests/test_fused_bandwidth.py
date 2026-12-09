import json
import subprocess
import sys
import unittest
from dataclasses import replace
from importlib.util import find_spec
from itertools import combinations, pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from test_fused_reduction import enumerate_fused_wire_feasibility, replay_fused_xml
from test_hierarchical_exact import TOPOLOGY, shared_rails

from commscheduler import (
    CapacityGroup,
    FusedReductionError,
    FusedReductionTrace,
    ReceiveReduce,
    Request,
    Slot,
    Topology,
    compile_fused_reduction,
    expand_fused_reduction,
    export_fused_reduction_xml,
    fused_reduction_document,
    read_fused_reduction,
    replay_plan,
    validate_fused_reduction,
)
from commscheduler.exact import _ExactUnproved
from commscheduler.fused_exact import _PackedEncoding


def _half_duplex():
    return replace(
        Topology.preset("complete", 2),
        capacity_groups=(CapacityGroup("half-duplex", 1, ((0, 1), (1, 0))),),
    )


def _overlapping_ports():
    topology, _ = shared_rails()
    groups = tuple(
        CapacityGroup(
            f"senders-{first}-{second}",
            1,
            tuple(
                (link.source, link.target)
                for link in topology.links
                if link.source in (first, second)
            ),
        )
        for first, second in combinations(range(3), 2)
    )
    return replace(topology, capacity_groups=groups)


def enumerate_wire_budget(topology, destinations, max_steps, wire_rounds):
    # Exact widths suffice, since adding an idle wire round cannot hurt a
    # feasible assignment. Smaller positive partitions occur in a padded row.
    return any(
        enumerate_fused_wire_feasibility(
            topology,
            destinations,
            tuple(end - start for start, end in pairwise((0, *cuts, wire_rounds))),
        )
        for steps in range(1, max_steps + 1)
        for cuts in combinations(range(1, wire_rounds), steps - 1)
    )


class FusedWireTraceTests(unittest.TestCase):
    def setUp(self):
        self.topology = _half_duplex()
        self.forward = ReceiveReduce(0, Slot(0, 0), Slot(1, 0), Slot(1, 1))
        self.backward = ReceiveReduce(0, Slot(1, 0), Slot(0, 0), Slot(0, 1), 1)
        self.trace = FusedReductionTrace(
            self.topology,
            Request("allreduce", 1),
            ((self.backward, self.forward),),
            ((1,), (1,)),
        )

    def test_half_duplex_exchange_keeps_step_scope_across_wire_rounds(self):
        original = fused_reduction_document(self.trace)
        self.assertEqual(original["steps"][0][0]["wire_round"], 1)
        self.assertNotIn("wire_round", original["steps"][0][1])
        restored = read_fused_reduction(original)
        self.assertEqual(restored, self.trace)
        stats = validate_fused_reduction(restored)
        self.assertEqual((stats.steps, stats.wire_rounds), (1, 2))
        self.assertEqual(dict(stats.capacity_group_peaks), {"half-duplex": 1})
        expanded = expand_fused_reduction(restored)
        self.assertEqual([len(operations) for operations in expanded.rounds], [1, 1, 2])
        self.assertEqual(expanded.rounds[0][0].source, self.forward.source)
        self.assertEqual(expanded.rounds[1][0].source, self.backward.source)
        self.assertEqual(replay_plan(expanded, ((7,), (11,))).values, ((18,), (18,)))
        native = export_fused_reduction_xml(restored)
        expected = ((18, frozenset(((0, 0), (1, 0)))),)
        self.assertEqual(replay_fused_xml(native, ((7,), (11,)), 1), (expected,) * 2)

    def test_wire_order_cannot_make_a_same_step_publication_visible(self):
        bad = replace(self.backward, source=self.forward.target)
        changed = replace(self.trace, steps=((self.forward, bad),))
        with self.assertRaisesRegex(ValueError, "step-start accumulators"):
            validate_fused_reduction(changed)

    def test_rejects_gaps_and_oversubscribed_wire_rounds(self):
        oversubscribed = replace(self.backward, wire_round=0)
        with self.assertRaisesRegex(ValueError, "wire round 0 exceeds capacity group"):
            validate_fused_reduction(
                replace(self.trace, steps=((self.forward, oversubscribed),))
            )
        gap = replace(self.backward, wire_round=10**9)
        with self.assertRaisesRegex(ValueError, "consecutive from zero"):
            validate_fused_reduction(replace(self.trace, steps=((self.forward, gap),)))


@unittest.skipUnless(find_spec("z3"), "exact packed fused planning requires z3-solver")
class ExactWireBudgetTests(unittest.TestCase):
    def test_cli_exports_a_checked_two_step_schedule_at_the_wire_bound(self):
        def run(*arguments, check=True):
            return subprocess.run(
                [sys.executable, "-m", "commscheduler", *arguments],
                check=check,
                capture_output=True,
                text=True,
            )

        with TemporaryDirectory() as folder:
            trace = Path(folder) / "trace.json"
            arguments = (
                "plan-fused",
                "allreduce",
                "--topology",
                str(TOPOLOGY),
                "--chunks",
                "2",
                "--max-steps",
                "2",
            )
            run(*arguments, "--max-wire-rounds", "4", "-o", str(trace))
            original = trace.read_bytes()
            report = json.loads(run("check-fused", str(trace)).stdout)
            self.assertEqual((report["steps"], report["wire_rounds"]), (2, 4))
            schedule = json.loads(
                run("export-fused", str(trace), "--format", "schedule").stdout
            )
            self.assertEqual(len(schedule["rounds"]), 6)
            xml = run("export-fused", str(trace), "--format", "commscheduler-xml").stdout
            self.assertEqual(xml.count('type="rrc"'), 16)
            rejected = run(
                *arguments, "--max-wire-rounds", "3", "-o", str(trace), check=False
            )
            self.assertIn("3 wire rounds", rejected.stderr)
            self.assertEqual(trace.read_bytes(), original)

    def test_half_duplex_planner_finds_exchange_with_one_dependency_step(self):
        request = Request("allreduce", 1)
        topology = _half_duplex()
        with self.assertRaises(FusedReductionError) as regular:
            compile_fused_reduction(topology, request, max_steps=2)
        self.assertEqual(regular.exception.reason, "infeasible")
        self.assertFalse(enumerate_wire_budget(topology, ((0, 1),), 1, 1))
        self.assertTrue(enumerate_wire_budget(topology, ((0, 1),), 1, 2))
        trace = compile_fused_reduction(
            topology, request, max_steps=1, max_wire_rounds=2
        )
        self.assertEqual(
            (len(trace.steps), validate_fused_reduction(trace).wire_rounds), (1, 2)
        )

    def test_shared_rail_reductions_prove_steps_and_second_objective(self):
        topology, _ = shared_rails()
        for request, destinations, old_steps, minimum in (
            (Request("allreduce", 2), ((0, 1, 2, 3),) * 2, 4, 4),
            (Request("reduce-scatter", 1), ((0,), (1,), (2,), (3,)), 3, 3),
        ):
            with self.subTest(request=request):
                baseline = compile_fused_reduction(topology, request, max_steps=5)
                self.assertEqual(len(baseline.steps), old_steps)
                self.assertFalse(
                    enumerate_wire_budget(topology, destinations, 2, minimum - 1)
                )
                self.assertTrue(
                    enumerate_wire_budget(topology, destinations, 2, minimum)
                )
                with self.assertRaises(FusedReductionError) as smaller:
                    compile_fused_reduction(
                        topology, request, max_steps=2, max_wire_rounds=minimum - 1
                    )
                self.assertEqual(smaller.exception.reason, "infeasible")
                trace = compile_fused_reduction(
                    topology, request, max_steps=5, max_wire_rounds=minimum + 2
                )
                stats = validate_fused_reduction(trace)
                self.assertEqual((stats.steps, stats.wire_rounds), (2, minimum))
                expanded = expand_fused_reduction(trace)
                self.assertEqual(len(expanded.rounds), 2 + minimum)
                inputs = tuple(
                    tuple(
                        rank * 17 + lane * 2
                        for lane in range(request.input_count(4, rank))
                    )
                    for rank in range(4)
                )
                native = replay_fused_xml(export_fused_reduction_xml(trace), inputs, 1)
                self.assertEqual(
                    tuple(tuple(value for value, _ in row) for row in native),
                    replay_plan(expanded, inputs).values,
                )

    def test_overlapping_capacity_groups_require_actually_packable_rounds(self):
        topology = _overlapping_ports()
        request = Request("allreduce", 1)
        self.assertFalse(enumerate_wire_budget(topology, ((0, 1, 2, 3),), 2, 5))
        self.assertTrue(
            enumerate_fused_wire_feasibility(topology, ((0, 1, 2, 3),), (3, 3))
        )
        with self.assertRaisesRegex(FusedReductionError, "5 wire rounds") as smaller:
            compile_fused_reduction(topology, request, max_steps=2, max_wire_rounds=5)
        self.assertEqual(smaller.exception.reason, "infeasible")
        trace = compile_fused_reduction(
            topology, request, max_steps=2, max_wire_rounds=6
        )
        stats = validate_fused_reduction(trace)
        self.assertEqual((stats.steps, stats.wire_rounds), (2, 6))

    def test_secondary_timeout_preserves_the_exact_contract(self):
        topology, _ = shared_rails()
        original = _PackedEncoding.witness

        def interrupt(encoding, steps, *, max_wire_rounds=None):
            if max_wire_rounds is not None:
                raise _ExactUnproved("timeout", "injected secondary interruption")
            return original(encoding, steps)

        with (
            patch.object(_PackedEncoding, "witness", interrupt),
            self.assertRaises(FusedReductionError) as stopped,
        ):
            compile_fused_reduction(
                topology, Request("allreduce", 2), max_steps=4, max_wire_rounds=7
            )
        self.assertEqual(stopped.exception.reason, "timeout")


if __name__ == "__main__":
    unittest.main()
