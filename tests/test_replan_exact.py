import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from importlib.util import find_spec
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

from test_replan import _fixture

from msccl import (
    CapacityGroup,
    CustomRequest,
    Link,
    Plan,
    Request,
    Slot,
    Topology,
    Transfer,
    compile_plan,
    export_msccl_xml,
    read_msccl_xml,
    simulate,
    simulate_runtime_program,
    validate,
)
from msccl.exact import _ExactUnproved
from msccl.io import plan_document, read_plan, topology_document
from msccl.replan import ReplanFailure, replan_collective


def _exhaustive(topology, seeds, goals, *, max_rounds=None):
    """Enumerate all reachable copy sets with simultaneous constrained sends."""
    frontier = {frozenset(seeds)}
    visited = set(frontier)
    rounds = 0
    best = None
    while frontier:
        for state in frontier:
            if goals <= state:
                score = len(state) - len(seeds), rounds
                best = score if best is None else min(best, score)
        if max_rounds is not None and rounds >= max_rounds:
            break

        following = set()
        for state in frontier:
            if best is not None and len(state) - len(seeds) >= best[0]:
                continue
            moves = [
                ((link.source, link.target), (payload, link.target))
                for payload, sender in state
                for link in topology.links
                if link.source == sender and (payload, link.target) not in state
            ]
            for size in range(1, len({arrival for _, arrival in moves}) + 1):
                for step in combinations(moves, size):
                    arrivals = {arrival for _, arrival in step}
                    if len(arrivals) != size:
                        continue
                    use = Counter(edge for edge, _ in step)
                    if any(
                        use[link.source, link.target] > link.capacity
                        for link in topology.links
                    ) or any(
                        sum(use[edge] for edge in group.links) > group.capacity
                        for group in topology.capacity_groups
                    ):
                        continue
                    if (result := state | arrivals) not in visited:
                        following.add(result)
        visited.update(following)
        frontier = following
        rounds += 1
    return best


def _staged_broadcast():
    base, target = _fixture("base"), _fixture("failed")
    narrowed = replace(
        base,
        links=tuple(
            replace(link, capacity=1) if (link.source, link.target) == (2, 3) else link
            for link in base.links
        ),
    )
    original = compile_plan(base, Request("broadcast", 4, 0))
    return replan_collective(original, narrowed).plan, target


def _tradeoff():
    source = Topology(4, (Link(0, 3, 3),))
    target = Topology(4, (Link(0, 1), Link(0, 3), Link(1, 3)))
    request = CustomRequest(
        (3, 0, 0, 0), ((), (), (), tuple((Slot(0, index),) for index in range(3)))
    )
    return compile_plan(source, request), target


def _xml_exchange():
    source = Topology.preset("complete", 3, capacity=2)
    links = tuple(link for link in source.links if (link.source, link.target) != (0, 2))
    target = Topology(
        3,
        links,
        (
            CapacityGroup(
                "fabric", 2, tuple((link.source, link.target) for link in links)
            ),
        ),
    )
    plan = compile_plan(source, Request("alltoall", 2))
    sends = plan.rounds[0]
    return replace(plan, rounds=(sends[:2], sends[2:])), target


class ExactReplanValidationTests(unittest.TestCase):
    def test_unchanged_schedule_and_completed_prefix_need_no_solver(self):
        source = Topology(3, (Link(0, 1), Link(1, 2)))
        target = Topology(3, (Link(0, 1),))
        request = CustomRequest((1, 0, 0), ((), ((Slot(0, 0),),), ()))
        plan = Plan(
            source,
            request,
            ((Transfer(Slot(0, 0), Slot(1, 0)),), (Transfer(Slot(1, 0), Slot(2, 0)),)),
            ((), (0,), ()),
        )
        with patch.dict(sys.modules, {"z3": None}):
            original = replan_collective(plan, source, exact_suffix=True)
            result = replan_collective(plan, target, exact_suffix=True, max_rounds=1)
        self.assertEqual((original.mode, original.optimality), ("unchanged", None))
        self.assertEqual(result.plan.rounds, plan.rounds[:1])
        proof = result.optimality
        self.assertEqual((proof.suffix_transfers, proof.suffix_rounds), (0, 0))
        self.assertEqual(proof.used_prefix_slots, (Slot(1, 0),))

    def test_reduction_outputs_use_order_preserving_default_repair(self):
        source = Topology.preset("complete", 3)
        target = replace(
            source,
            links=tuple(
                link for link in source.links if (link.source, link.target) != (0, 1)
            ),
        )
        original = compile_plan(source, Request("allreduce", 1))
        with self.assertRaises(ReplanFailure) as error:
            replan_collective(original, target, exact_suffix=True)
        self.assertEqual(error.exception.reason, "exact-suffix-unsupported")
        self.assertEqual(replan_collective(original, target).mode, "repaired")


@unittest.skipUnless(find_spec("z3"), "z3-solver is an optional dependency")
class ExactReplanTests(unittest.TestCase):
    def test_pinned_case_reuses_prefix_and_matches_fresh_traffic(self):
        previous, target = _staged_broadcast()
        opts = dict(exact_suffix=True, max_rounds=4, max_extra_transfers=0)
        optimized = replan_collective(previous, target, **opts)
        original_repair = replan_collective(previous, target)
        fresh = compile_plan(target, previous.request)
        self.assertEqual(optimized, replan_collective(previous, target, **opts))
        self.assertEqual((optimized.mode, optimized.preserved_rounds), ("optimized", 2))
        self.assertEqual(optimized.plan.rounds[:2], previous.rounds[:2])
        self.assertEqual(
            [
                (stats.transfers, stats.rounds)
                for stats in map(
                    validate, (original_repair.plan, optimized.plan, fresh)
                )
            ],
            [(16, 7), (12, 4), (12, 3)],
        )
        seeds = {(index, rank) for rank in (0, 1) for index in range(4)}
        seeds.update((index, 2) for index in (0, 1))
        required = {(index, rank) for rank in range(4) for index in range(4)}
        proof = optimized.optimality
        self.assertEqual(
            (proof.suffix_transfers, proof.suffix_rounds),
            _exhaustive(target, seeds, required),
        )
        self.assertEqual(
            proof.used_prefix_slots,
            tuple(
                Slot(rank, index)
                for rank, count in ((1, 4), (2, 2))
                for index in range(count)
            ),
        )
        self.assertEqual(optimized.plan, read_plan(plan_document(optimized.plan)))
        inputs = [[4, 11, 29, 37], [], [], []]
        self.assertEqual(simulate(optimized.plan, inputs), ((4, 11, 29, 37),) * 4)

    def test_optimized_exchange_replays_values_and_origins_in_runtime_xml(self):
        original, target = _xml_exchange()
        optimized = replan_collective(original, target, exact_suffix=True)
        self.assertEqual(optimized.preserved_rounds, 1)
        self.assertEqual(optimized.plan.rounds[:1], original.rounds[:1])
        self.assertEqual(
            (optimized.optimality.suffix_transfers, optimized.optimality.suffix_rounds),
            (12, 6),
        )
        fresh = compile_plan(target, original.request)
        inputs = [[33 * rank + index for index in range(6)] for rank in range(3)]
        self.assertEqual(
            simulate_runtime_program(
                read_msccl_xml(export_msccl_xml(optimized.plan)), inputs
            ),
            simulate_runtime_program(read_msccl_xml(export_msccl_xml(fresh)), inputs),
        )

    def test_transfer_first_objective_and_bounded_rounds_match_exhaustive_search(self):
        plan, target = _tradeoff()
        seeds, goals = (
            {(index, 0) for index in range(3)},
            {(index, 3) for index in range(3)},
        )
        for max_rounds, expected in ((None, (3, 3)), (2, (4, 2))):
            with self.subTest(max_rounds=max_rounds):
                result = replan_collective(
                    plan,
                    target,
                    max_rounds=max_rounds,
                    max_extra_transfers=1,
                    exact_suffix=True,
                )
                self.assertEqual(
                    _exhaustive(target, seeds, goals, max_rounds=max_rounds), expected
                )
                proof = result.optimality
                self.assertEqual(
                    (proof.suffix_transfers, proof.suffix_rounds), expected
                )
                self.assertEqual(result.extra_transfers, expected[0] - 3)
        with self.assertRaises(ReplanFailure) as error:
            replan_collective(
                plan, target, exact_suffix=True, max_rounds=2, max_extra_transfers=0
            )
        self.assertEqual(error.exception.reason, "exact-suffix-budget")

    def test_overlapping_fabric_budgets_match_exhaustive_search(self):
        links = (Link(0, 1, 2), Link(0, 2, 2), Link(1, 3, 2), Link(2, 3, 2))
        target = Topology(
            4,
            links,
            (
                CapacityGroup("injection", 2, ((0, 1), (0, 2))),
                CapacityGroup("crossbar", 1, ((0, 2), (1, 3))),
            ),
        )
        request = Request("broadcast", 2, 0)
        plan = compile_plan(Topology.preset("complete", 4, capacity=2), request)
        result = replan_collective(plan, target, exact_suffix=True)
        self.assertEqual(result.preserved_rounds, 0)
        seeds, goals = (
            {(0, 0), (1, 0)},
            {(index, rank) for index in (0, 1) for rank in range(4)},
        )
        proof = result.optimality
        self.assertEqual(
            (proof.suffix_transfers, proof.suffix_rounds),
            _exhaustive(target, seeds, goals),
        )
        self.assertEqual(
            validate(result.plan).capacity_group_peaks,
            (("crossbar", 1), ("injection", 2)),
        )

    def test_aliases_share_a_real_prefix_slot_and_one_new_delivery(self):
        source = Topology(3, (Link(0, 1, 2), Link(0, 2)))
        target = Topology(3, (Link(0, 1, 2), Link(1, 2)))
        value = Slot(0, 0)
        request = CustomRequest(
            (1, 0, 0), ((), ((value,), (value,)), ((value,), (value,)))
        )
        prefix = (Transfer(value, Slot(1, 0)), Transfer(value, Slot(1, 1)))
        plan = Plan(
            source,
            request,
            (prefix, (Transfer(value, Slot(2, 0)),)),
            ((), (1, 1), (0, 0)),
        )
        result = replan_collective(plan, target, exact_suffix=True)
        self.assertEqual(
            result.plan.rounds, (prefix, (Transfer(Slot(1, 0), Slot(2, 0)),))
        )
        self.assertEqual(result.plan.outputs, ((), (0, 0), (0, 0)))
        self.assertEqual(result.optimality.used_prefix_slots, (Slot(1, 0),))
        self.assertEqual(
            simulate(result.plan, [[13], [], []]), ((), (13, 13), (13, 13))
        )

    def test_exact_mode_can_remove_an_unreachable_old_relay(self):
        request = CustomRequest((1, 0, 0, 0), ((), (), (), ((Slot(0, 0),),)))
        source = Topology(4, (Link(0, 1), Link(1, 2), Link(2, 3)))
        target = Topology(4, (Link(0, 3), Link(1, 2), Link(2, 3)))
        original = compile_plan(source, request)
        result = replan_collective(original, target, exact_suffix=True)
        self.assertEqual(result.plan.rounds, ((Transfer(Slot(0, 0), Slot(3, 0)),),))
        self.assertEqual(simulate(result.plan, [[19], [], [], []]), ((), (), (), (19,)))

    def test_unproved_bounds_and_solver_status_are_explicit(self):
        plan, target = _tradeoff()
        for reason in ("solver-unknown", "timeout"):
            with (
                self.subTest(reason=reason),
                patch(
                    "msccl.replan_exact._SeededEncoding.witness",
                    side_effect=_ExactUnproved(reason, "unproved"),
                ),
                self.assertRaises(ReplanFailure) as error,
            ):
                replan_collective(plan, target, exact_suffix=True)
            self.assertEqual(error.exception.reason, f"exact-{reason}")
        with (
            patch("msccl.replan_exact._MAX_MODEL_TERMS", 50),
            self.assertRaises(ReplanFailure) as error,
        ):
            replan_collective(plan, target, exact_suffix=True)
        self.assertEqual(error.exception.reason, "exact-model-limit")

    def test_cli_reports_proof_and_bounded_failure(self):
        previous, target = _staged_broadcast()
        workspace = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as work:
            topology = Path(work) / "target.json"
            topology.write_text(json.dumps(topology_document(target)))
            command = [
                sys.executable,
                "-m",
                "msccl",
                "replan",
                "-",
                str(topology),
                "--exact-suffix",
                "--details",
                "--max-rounds",
            ]
            payload = json.dumps(plan_document(previous))
            result = subprocess.run(
                [*command, "4"],
                cwd=workspace,
                input=payload,
                capture_output=True,
                text=True,
                check=True,
            )
            failure = subprocess.run(
                [*command, "3"],
                cwd=workspace,
                input=payload,
                capture_output=True,
                text=True,
                check=False,
            )
        document = json.loads(result.stdout)
        self.assertEqual(document["preserved_rounds"], 2)
        self.assertEqual(document["optimality"]["suffix_transfers"], 6)
        self.assertEqual(document["optimality"]["suffix_rounds"], 2)
        self.assertEqual(len(document["optimality"]["used_prefix_slots"]), 6)
        self.assertNotEqual(failure.returncode, 0)
        self.assertIn("no copy suffix fits", failure.stderr)


if __name__ == "__main__":
    unittest.main()
