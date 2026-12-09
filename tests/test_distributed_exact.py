import json
import subprocess
import sys
import unittest
from dataclasses import replace
from importlib.util import find_spec
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from test_distributed import _HOSTS, _REPO, _TOPOLOGY, _expected, _fixture, _inputs

from commscheduler import (
    CapacityGroup,
    RankGroup,
    Request,
    Slot,
    Topology,
    compile_distributed_alltoall,
    compile_plan,
    distributed_alltoall_document,
    export_commscheduler_xml,
    read_distributed_alltoall,
    read_commscheduler_xml,
    replay_plan,
    replay_runtime_program,
    validate,
)


def _mixed_cases():
    large, hosts = _fixture()
    small = Topology(
        large.ranks,
        tuple(replace(link, capacity=1, cost=1) for link in large.links),
        (CapacityGroup("shared", 1, ((0, 1), (0, 2))),),
    )
    return hosts, ((small, 4, 3), (large, 6, 5))


def _mandatory_group_origins(topology):
    """Find distinct inputs whose delivery crosses a cut covered by the group."""
    group = set(topology.capacity_groups[0].links)
    required = set()
    ranks = set(range(topology.ranks))
    for count in range(1, topology.ranks):
        for inside in map(set, combinations(sorted(ranks), count)):
            outward = {
                (link.source, link.target)
                for link in topology.links
                if link.source in inside and link.target not in inside
            }
            if outward and outward <= group:
                required.update(product(inside, ranks - inside))
    return required


def _group_uses(result):
    group = set(result.plan.topology.capacity_groups[0].links)
    return sum(
        (op.source.rank, op.target.rank) in group
        for round_ in result.plan.rounds
        for op in round_
    )


class DistributedExactOptionsTests(unittest.TestCase):
    def test_requires_a_round_cap_and_explicit_valid_search_options(self):
        topology, hosts = _fixture()
        cases = (
            ({"mode": "exact"}, "requires max_rounds"),
            ({"mode": "exact", "max_rounds": False}, "max_rounds must be an integer"),
            ({"mode": "exact", "max_rounds": 6, "timeout_ms": 0}, "timeout_ms"),
            ({"max_rounds": 6}, "require exact distributed planning"),
        )
        for options, message in cases:
            with (
                self.subTest(options=options),
                self.assertRaisesRegex(ValueError, message),
            ):
                compile_distributed_alltoall(topology, hosts, **options)

    def test_trivial_and_structurally_too_short_caps_need_no_solver(self):
        topology, hosts = _fixture()
        with patch.dict("sys.modules", {"z3": None}):
            local = compile_distributed_alltoall(
                Topology(1, ()), (RankGroup(0, (0,)),), mode="exact", max_rounds=0
            )
            self.assertEqual(local.routes, ())
            self.assertEqual(local.plan.rounds, ())
            self.assertEqual(replay_plan(local.plan, [[25]]).values, ((25,),))
            with self.assertRaisesRegex(ValueError, "no route that fits"):
                compile_distributed_alltoall(
                    topology, hosts, mode="exact", max_rounds=1
                )
            with self.assertRaisesRegex(ValueError, "requires z3-solver"):
                compile_distributed_alltoall(
                    topology, hosts, mode="exact", max_rounds=5
                )

    def test_work_and_time_budgets_are_distinct_from_unsatisfiability(self):
        topology, hosts = _fixture()
        with patch("commscheduler.distributed_exact._Encoding") as encoding:
            with self.assertRaisesRegex(
                ValueError, "work item budget.*minimum remains unproved"
            ) as work:
                compile_distributed_alltoall(
                    topology, hosts, mode="exact", max_rounds=8, max_work_items=350
                )
            encoding.assert_not_called()
        self.assertEqual(work.exception.reason, "work-limit")
        with (
            patch("commscheduler.distributed._exact_deadline", return_value=0),
            self.assertRaisesRegex(ValueError, "timed out") as timeout,
        ):
            compile_distributed_alltoall(topology, hosts, mode="exact", max_rounds=8)
        self.assertEqual(timeout.exception.reason, "timeout")


@unittest.skipUnless(find_spec("z3"), "exact tests require z3-solver")
class DistributedExactTests(unittest.TestCase):
    def test_both_mixed_capacity_gaps_close_with_independent_lower_bounds(self):
        hosts, cases = _mixed_cases()
        inputs = _inputs(4, 1)
        expected = _expected(4, 1)
        origins = tuple(
            tuple((Slot(src, target),) for src in range(4)) for target in range(4)
        )
        for topology, previous, minimum in cases:
            with self.subTest(group=topology.capacity_groups[0].name):
                greedy = compile_distributed_alltoall(topology, hosts)
                self.assertEqual(validate(greedy.plan).rounds, previous)
                self.assertEqual(_group_uses(greedy), previous)
                self.assertEqual(len(_mandatory_group_origins(topology)), minimum)
                self.assertEqual(topology.capacity_groups[0].capacity, 1)
                exact = compile_distributed_alltoall(
                    topology, hosts, mode="exact", max_rounds=8, timeout_ms=1500
                )
                stats = validate(exact.plan)
                self.assertEqual(
                    (stats.rounds, stats.transfers, _group_uses(exact)),
                    (minimum, 16, minimum),
                )
                self.assertEqual(exact.mode, "exact")
                with self.assertRaisesRegex(
                    ValueError, r"unsatisfiable for the candidate routes"
                ):
                    compile_distributed_alltoall(
                        topology, hosts, mode="exact", max_rounds=minimum - 1
                    )
                reference = compile_plan(
                    topology, Request("alltoall", 1), routing="exact", timeout_ms=1500
                )
                self.assertEqual(validate(reference).rounds, minimum)
                self.assertEqual(replay_plan(reference, inputs).values, expected)
                self.assertEqual(replay_plan(exact.plan, inputs).values, expected)
                witness = distributed_alltoall_document(exact)
                self.assertEqual(read_distributed_alltoall(witness), exact)
                result = replay_runtime_program(
                    read_commscheduler_xml(export_commscheduler_xml(exact.plan)), inputs
                )
                self.assertEqual((result.values, result.origins), (expected, origins))

    def test_template_round_floors_and_relay_paths_are_preserved(self):
        topology = Topology.preset("line", 2)
        request = Request("alltoall", 1)
        template = compile_plan(topology, request)
        delayed = replace(template, rounds=((), ()) + template.rounds)
        hosts = (RankGroup(0, (0, 1)),)
        exact = compile_distributed_alltoall(
            topology, hosts, local_template=delayed, mode="exact", max_rounds=9
        )
        self.assertEqual(tuple(route.rounds for route in exact.routes), ((2,), (2,)))
        self.assertEqual(validate(exact.plan).rounds, 3)

        ring = Topology.preset("ring", 3)
        singleton_hosts = tuple(RankGroup(rank, (rank,)) for rank in range(3))
        exact = compile_distributed_alltoall(
            ring, singleton_hosts, allow_relay=True, mode="exact", max_rounds=8
        )
        self.assertEqual(validate(exact.plan).rounds, 3)
        self.assertEqual(replay_plan(exact.plan, _inputs(3, 1)).values, _expected(3, 1))
        self.assertEqual(
            next(
                route.path
                for route in exact.routes
                if (route.source, route.target) == (0, 2)
            ),
            (0, 1, 2),
        )

    def test_unknown_solver_result_never_returns_a_claimed_minimum(self):
        import z3

        topology, hosts = _fixture()
        with (
            patch.object(z3.Solver, "check", return_value=z3.unknown),
            patch.object(z3.Solver, "reason_unknown", return_value="model interrupted"),
            self.assertRaisesRegex(
                ValueError, "model interrupted.*minimum remains unproved"
            ) as error,
        ):
            compile_distributed_alltoall(topology, hosts, mode="exact", max_rounds=8)
        self.assertEqual(error.exception.reason, "solver-unknown")

    def test_cli_exports_exact_witness_and_preserves_output_on_short_cap(self):
        command = [
            sys.executable,
            "-m",
            "commscheduler",
            "plan-distributed-alltoall",
            "--topology",
            _TOPOLOGY,
            "--hierarchy",
            _HOSTS,
            "--mode",
            "exact",
            "--format",
            "witness",
        ]
        with TemporaryDirectory() as temp:
            file = Path(temp) / "exact.json"
            subprocess.run(
                [*command, "--max-rounds", "6", "-o", file],
                cwd=_REPO,
                check=True,
                timeout=15,
            )
            retained = file.read_bytes()
            failure = subprocess.run(
                [*command, "--max-rounds", "4", "-o", file],
                cwd=_REPO,
                capture_output=True,
                text=True,
                check=False,
                timeout=15,
            )
            self.assertEqual(failure.returncode, 2)
            self.assertIn("unsatisfiable for the candidate routes", failure.stderr)
            self.assertEqual(file.read_bytes(), retained)
            verified = subprocess.run(
                [sys.executable, "-m", "commscheduler", "check-distributed", file],
                cwd=_REPO,
                capture_output=True,
                text=True,
                check=True,
                timeout=15,
            )
            report = json.loads(verified.stdout)
            self.assertEqual(
                (report["mode"], report["schedule"]["rounds"]), ("exact", 5)
            )
