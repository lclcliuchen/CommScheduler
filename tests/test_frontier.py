import json
import unittest
from dataclasses import replace
from importlib.util import find_spec
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

from commscheduler import (
    Request,
    Slot,
    Topology,
    compile_plan,
    export_commscheduler_xml,
    read_commscheduler_xml,
    replay_plan,
    replay_runtime_program,
    validate,
)
from commscheduler.exact import _Encoding, _ExactUnproved
from commscheduler.frontier import compile_pareto_frontier
from commscheduler.io import read_custom_collective, read_topology

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _tradeoff():
    return (
        read_topology(json.loads((_EXAMPLES / "pareto-topology.json").read_text())),
        read_custom_collective(
            json.loads((_EXAMPLES / "pareto-collective.json").read_text())
        ),
    )


def _enumerate_copy_horizons(topology, destinations, upper):
    """Exhaustively explore one-chunk copy states, including redundant sends."""
    costs = {frozenset((0,)): 0}
    best = [None]
    for _ in range(upper):
        following = {}
        for present, total in costs.items():
            possible = tuple(
                (link.source, link.target)
                for link in topology.links
                if link.source in present
            )
            for count in range(len(possible) + 1):
                for moves in combinations(possible, count):
                    if any(
                        sum(edge in group.links for edge in moves) > group.capacity
                        for group in topology.capacity_groups
                    ):
                        continue
                    received = present.union(target for _, target in moves)
                    candidate = total + count
                    following[received] = min(
                        candidate, following.get(received, candidate)
                    )
        costs = following
        best.append(
            min(
                (cost for state, cost in costs.items() if destinations <= state),
                default=None,
            )
        )
    return best


def _metrics(result):
    return [(point.rounds, point.transfers) for point in result.points]


class FrontierOptionsTests(unittest.TestCase):
    def test_requires_explicit_valid_round_and_time_bounds(self):
        topology, request = _tradeoff()
        for rounds, timeout, message in (
            (True, 1000, "max_rounds must"),
            (-1, 1000, "max_rounds must"),
            (None, 1000, "max_rounds must"),
            (3, 0, "timeout_ms must"),
            (3, None, "timeout_ms must"),
        ):
            with (
                self.subTest(rounds=rounds, timeout=timeout),
                self.assertRaisesRegex(ValueError, message),
            ):
                compile_pareto_frontier(
                    topology, request, max_rounds=rounds, timeout_ms=timeout
                )
        with self.assertRaisesRegex(ValueError, "requires a Topology"):
            compile_pareto_frontier(None, request, max_rounds=3, timeout_ms=1000)

    def test_proven_empty_and_local_cases_do_not_need_the_solver(self):
        topology, request = _tradeoff()
        with patch.dict("sys.modules", {"z3": None}):
            for bound in (0, 1):
                result = compile_pareto_frontier(
                    topology, request, max_rounds=bound, timeout_ms=1000
                )
                self.assertTrue(result.complete)
                self.assertEqual(result.termination, "round-bound")
                self.assertEqual(result.points, ())
            local = compile_pareto_frontier(
                Topology(1, ()),
                Request("allgather", 1),
                max_rounds=0,
                timeout_ms=1000,
            )
            self.assertTrue(local.complete)
            self.assertEqual(_metrics(local), [(0, 0)])
            self.assertEqual(
                replay_plan(local.points[0].plan, ((19,),)).values, ((19,),)
            )
            unreachable = compile_pareto_frontier(
                Topology(5, topology.links[:1]),
                request,
                max_rounds=4,
                timeout_ms=1000,
            )
            self.assertTrue(unreachable.complete)
            self.assertEqual(unreachable.termination, "unreachable")
            self.assertEqual(unreachable.points, ())
            self.assertIn("cannot reach", unreachable.detail)
            with self.assertRaisesRegex(ValueError, "requires z3-solver"):
                compile_pareto_frontier(
                    topology, request, max_rounds=3, timeout_ms=1000
                )

    def test_preparation_limits_are_diagnostic_and_do_not_invent_a_proof(self):
        topology, request = _tradeoff()
        with patch("commscheduler.exact._MAX_LAYOUT_SLOTS", 1):
            result = compile_pareto_frontier(
                topology, request, max_rounds=3, timeout_ms=1000
            )
            self.assertFalse(result.complete)
            self.assertEqual(
                (result.proven_through, result.termination), (-1, "model-limit")
            )
        with patch("commscheduler.exact._MAX_MODEL_TERMS", 1):
            result = compile_pareto_frontier(
                topology, request, max_rounds=3, timeout_ms=1000
            )
            self.assertFalse(result.complete)
            self.assertEqual(
                (result.proven_through, result.termination), (1, "model-limit")
            )


@unittest.skipUnless(find_spec("z3"), "z3-solver is an optional dependency")
class FrontierProofTests(unittest.TestCase):
    def test_two_nondominated_points_match_exhaustive_enumeration_and_xml(self):
        topology, request = _tradeoff()
        expected = _enumerate_copy_horizons(topology, {3, 4}, 5)
        self.assertEqual(expected, [None, None, 4, 3, 3, 3])
        frontier = compile_pareto_frontier(
            topology, request, max_rounds=5, timeout_ms=1000
        )
        self.assertTrue(frontier.complete)
        self.assertEqual(frontier.termination, "transfer-floor")
        self.assertEqual(_metrics(frontier), [(2, 4), (3, 3)])
        inputs = ((29,), (), (), (), ())
        for point in frontier.points:
            stats = validate(point.plan)
            self.assertEqual(
                (stats.rounds, stats.transfers), (point.rounds, point.transfers)
            )
            self.assertEqual(point.transfers, expected[point.rounds])
            self.assertEqual(
                replay_plan(point.plan, inputs).values, ((), (), (), (29,), (29,))
            )
            xml = read_commscheduler_xml(export_commscheduler_xml(point.plan))
            self.assertEqual(
                replay_runtime_program(xml, inputs, request=request).origins,
                ((), (), (), ((Slot(0, 0),),), ((Slot(0, 0),),)),
            )
        self.assertEqual(
            len(compile_plan(topology, request, routing="exact").rounds),
            frontier.points[0].rounds,
        )

    def test_capacity_and_publication_bounds_prove_complete_frontiers(self):
        topology, request = _tradeoff()
        cap = replace(
            topology,
            capacity_groups=(
                replace(topology.capacity_groups[0], capacity=1),
                topology.capacity_groups[1],
            ),
        )
        self.assertEqual(
            _enumerate_copy_horizons(cap, {3, 4}, 3), [None, None, None, 3]
        )
        empty = compile_pareto_frontier(cap, request, max_rounds=2, timeout_ms=1000)
        self.assertTrue(empty.complete)
        self.assertEqual(empty.points, ())
        slow = compile_pareto_frontier(cap, request, max_rounds=3, timeout_ms=1000)
        self.assertEqual(_metrics(slow), [(3, 3)])
        fork = Topology(5, topology.links[:-1])
        proof = compile_pareto_frontier(fork, request, max_rounds=100, timeout_ms=1000)
        self.assertTrue(proof.complete)
        self.assertEqual(proof.termination, "publication-bound")
        self.assertEqual(_metrics(proof), [(2, 4)])

    def test_sum_provenance_and_transfer_floor(self):
        topology = Topology.preset("ring", 2)
        request = Request("allreduce", 1)
        result = compile_pareto_frontier(
            topology, request, max_rounds=5, timeout_ms=1000
        )
        self.assertTrue(result.complete)
        self.assertEqual(_metrics(result), [(2, 2)])
        self.assertEqual(
            replay_plan(result.points[0].plan, ((8,), (-2,))).values, ((6,), (6,))
        )

    def test_optional_cut_budget_preserves_the_same_frontier(self):
        topology, request = _tradeoff()
        with patch("commscheduler.exact._CUT_WORK_ITEMS", 1):
            result = compile_pareto_frontier(
                topology, request, max_rounds=5, timeout_ms=1000
            )
        self.assertTrue(result.complete)
        self.assertEqual(_metrics(result), [(2, 4), (3, 3)])

    def test_rejects_a_witness_that_contradicts_the_transfer_floor(self):
        topology, request = _tradeoff()
        with (
            patch("commscheduler.frontier._transfer_floor", return_value=99),
            self.assertRaisesRegex(RuntimeError, "contradicted the proven bounds"),
        ):
            compile_pareto_frontier(topology, request, max_rounds=5, timeout_ms=1000)

    def test_improves_a_feasible_seed_at_the_same_round_horizon(self):
        topology, request = _tradeoff()
        edges = (*topology.links[:-1], replace(topology.links[-1], source=1))
        alternate = Topology(5, edges)
        original = _Encoding.witness

        def seed_split_path(encoding, rounds, *, max_transfers=None):
            if max_transfers is not None:
                return original(encoding, rounds, max_transfers=max_transfers)
            while len(encoding.sends) < rounds:
                encoding._append_round()
            edge = next(
                index
                for index, link in enumerate(encoding.links)
                if (link.source, link.target) == (2, 4)
            )
            encoding.solver.push()
            try:
                encoding.solver.add(encoding.sends[1][edge][0])
                return original(encoding, rounds)
            finally:
                encoding.solver.pop()

        with patch.object(_Encoding, "witness", seed_split_path):
            result = compile_pareto_frontier(
                alternate, request, max_rounds=2, timeout_ms=1000
            )
        self.assertTrue(result.complete)
        self.assertEqual(_metrics(result), [(2, 3)])

    def test_distinct_chunks_with_the_same_targets_keep_their_own_transfer_floor(self):
        topology, _ = _tradeoff()
        request = Request("broadcast", 2, 0)
        result = compile_pareto_frontier(
            topology, request, max_rounds=6, timeout_ms=1000
        )
        self.assertTrue(result.complete)
        self.assertEqual(_metrics(result), [(3, 8)])
        self.assertEqual(
            replay_plan(result.points[0].plan, ((7, 8), (), (), (), ())).values,
            ((7, 8),) * 5,
        )

    def test_partial_proofs_survive_a_model_or_time_limit(self):
        topology, request = _tradeoff()
        with patch("commscheduler.exact._MAX_MODEL_TERMS", 30):
            limited = compile_pareto_frontier(
                topology, request, max_rounds=4, timeout_ms=1000
            )
        self.assertEqual(_metrics(limited), [(2, 4)])
        self.assertFalse(limited.complete)
        self.assertEqual(
            (limited.proven_through, limited.termination), (2, "model-limit")
        )
        with patch("commscheduler.exact._MAX_MODEL_TERMS", 15):
            early = compile_pareto_frontier(
                topology, request, max_rounds=4, timeout_ms=1000
            )
        self.assertEqual((early.proven_through, early.termination), (1, "model-limit"))
        self.assertEqual(early.points, ())

        original = _Encoding.witness

        def stopped(encoding, rounds, *, max_transfers=None):
            if rounds == 3:
                raise _ExactUnproved("timeout", "proof deadline reached at round 3")
            return original(encoding, rounds, max_transfers=max_transfers)

        with patch.object(_Encoding, "witness", stopped):
            timed = compile_pareto_frontier(
                topology, request, max_rounds=4, timeout_ms=1000
            )
        self.assertEqual(_metrics(timed), [(2, 4)])
        self.assertFalse(timed.complete)
        self.assertEqual((timed.proven_through, timed.termination), (2, "timeout"))

        def unproved(encoding, rounds, *, max_transfers=None):
            if max_transfers is not None:
                raise _ExactUnproved("solver-unknown", "traffic bound remains unproved")
            return original(encoding, rounds, max_transfers=max_transfers)

        with patch.object(_Encoding, "witness", unproved):
            interrupted = compile_pareto_frontier(
                topology, request, max_rounds=4, timeout_ms=1000
            )
        self.assertEqual(interrupted.points, ())
        self.assertEqual(
            (interrupted.proven_through, interrupted.termination), (1, "solver-unknown")
        )
