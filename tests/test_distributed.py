import json
import subprocess
import sys
import unittest
from dataclasses import replace
from importlib.util import find_spec
from itertools import pairwise, product
from pathlib import Path
from tempfile import TemporaryDirectory

from commscheduler import (
    Link,
    RankGroup,
    Request,
    Slot,
    Topology,
    Transfer,
    compile_distributed_alltoall,
    compile_plan,
    distributed_alltoall_document,
    export_commscheduler_xml,
    read_distributed_alltoall,
    read_hierarchy,
    read_commscheduler_xml,
    replay_plan,
    replay_runtime_program,
    validate,
    validate_distributed_alltoall,
)
from commscheduler.io import plan_document, read_plan, read_topology

_REPO = Path(__file__).resolve().parents[1]
_TOPOLOGY = "examples/distributed-two-rail-topology.json"
_HOSTS = "examples/hierarchy-two-groups.json"


def _fixture():
    return (
        read_topology(json.loads((_REPO / _TOPOLOGY).read_text())),
        read_hierarchy(json.loads((_REPO / _HOSTS).read_text())),
    )


def _inputs(ranks, chunks):
    return tuple(
        tuple(100 * source + index for index in range(ranks * chunks))
        for source in range(ranks)
    )


def _expected(ranks, chunks):
    return tuple(
        tuple(
            100 * source + target * chunks + lane
            for source in range(ranks)
            for lane in range(chunks)
        )
        for target in range(ranks)
    )


def _rounds_and_transfers(result):
    stats = validate(result.plan)
    return stats.rounds, stats.transfers


class DistributedTests(unittest.TestCase):
    def test_parallel_rails_and_mixed_capacity_replay(self):
        topology, hosts = _fixture()
        result = compile_distributed_alltoall(topology, hosts, chunks=2)
        validate_distributed_alltoall(result)
        self.assertEqual(_rounds_and_transfers(result), (12, 32))
        self.assertEqual(validate(result.plan).capacity_group_peaks, (("uplink", 1),))
        self.assertEqual(len(result.routes), 24)
        remote_edges = {
            (a, b)
            for route in result.routes
            for a, b in pairwise(route.path)
            if a // 2 != b // 2
        }
        self.assertEqual(remote_edges, {(0, 2), (2, 0), (1, 3), (3, 1)})
        self.assertEqual(
            replay_plan(result.plan, _inputs(4, 2)).values, _expected(4, 2)
        )
        replay = replay_runtime_program(
            read_commscheduler_xml(export_commscheduler_xml(result.plan)), _inputs(4, 2)
        )
        self.assertEqual(replay.values, _expected(4, 2))
        self.assertEqual(
            replay.origins[3],
            tuple(
                (Slot(source, 6 + lane),) for source in range(4) for lane in range(2)
            ),
        )
        self.assertEqual(
            read_distributed_alltoall(distributed_alltoall_document(result)), result
        )

    def test_barrier_mode_preserves_route_choices_and_changes_rounds(self):
        topology, hosts = _fixture()
        pipelined = compile_distributed_alltoall(topology, hosts)
        staged = compile_distributed_alltoall(topology, hosts, mode="staged")
        self.assertEqual(_rounds_and_transfers(pipelined), (6, 16))
        self.assertEqual(_rounds_and_transfers(staged), (7, 16))
        self.assertEqual(
            tuple(route.path for route in pipelined.routes),
            tuple(route.path for route in staged.routes),
        )
        self.assertEqual(
            replay_plan(staged.plan, _inputs(4, 1)).values, _expected(4, 1)
        )
        with self.assertRaisesRegex(ValueError, "phase boundary"):
            validate_distributed_alltoall(replace(pipelined, mode="staged"))

    def test_reuses_local_template_with_its_round_floor(self):
        topology, hosts = _fixture()
        template = compile_plan(Topology.preset("ring", 2), Request("alltoall", 1))
        delayed = replace(template, rounds=((), ()) + template.rounds)
        result = compile_distributed_alltoall(topology, hosts, local_template=delayed)
        local = [
            route for route in result.routes if route.source // 2 == route.target // 2
        ]
        self.assertEqual(len(local), 4)
        self.assertTrue(all(route.rounds[0] >= 2 for route in local))
        self.assertEqual(
            replay_plan(result.plan, _inputs(4, 1)).values, _expected(4, 1)
        )
        with self.assertRaisesRegex(ValueError, "requested chunk count"):
            compile_distributed_alltoall(
                topology, hosts, chunks=2, local_template=template
            )
        with self.assertRaisesRegex(ValueError, "rank count does not match"):
            compile_distributed_alltoall(
                topology, (RankGroup(0, (0, 1, 2, 3)),), local_template=template
            )

    def test_uses_physical_rank_ids_with_noncontiguous_host_members(self):
        topology = Topology.preset("complete", 4)
        template = compile_plan(Topology.preset("complete", 2), Request("alltoall", 1))
        hosts = (RankGroup(2, (0, 2)), RankGroup(3, (1, 3)))
        result = compile_distributed_alltoall(
            topology, reversed(hosts), local_template=template
        )
        self.assertEqual(result.hosts, hosts)
        self.assertEqual(
            replay_plan(result.plan, _inputs(4, 1)).values, _expected(4, 1)
        )
        self.assertEqual(_rounds_and_transfers(result), (1, 12))
        local = next(
            route for route in result.routes if (route.source, route.target) == (0, 2)
        )
        self.assertEqual(local.path, (0, 2))

    def test_declines_a_template_whose_physical_hop_does_not_exist(self):
        local = Topology.preset("line", 3)
        template = compile_plan(Topology.preset("complete", 3), Request("alltoall", 1))
        with self.assertRaisesRegex(ValueError, "unavailable directed link"):
            compile_distributed_alltoall(
                local, (RankGroup(0, (0, 1, 2)),), local_template=template
            )
        broken = replace(local, links=local.links[:1])
        with self.assertRaisesRegex(ValueError, "cannot synthesize local AllToAll"):
            compile_distributed_alltoall(broken, (RankGroup(0, (0, 1, 2)),))

    def test_can_stitch_three_heterogeneous_hosts_through_relays(self):
        links = ((0, 1), (1, 0), (1, 2), (2, 3), (3, 4), (4, 3), (3, 0))
        topology = Topology(5, tuple(Link(*edge) for edge in links))
        hosts = (RankGroup(0, (0, 1)), RankGroup(2, (2,)), RankGroup(3, (3, 4)))
        with self.assertRaisesRegex(ValueError, "no direct host route"):
            compile_distributed_alltoall(topology, hosts)
        result = compile_distributed_alltoall(
            topology, hosts, allow_relay=True, mode="staged"
        )
        self.assertEqual(
            replay_plan(result.plan, _inputs(5, 1)).values, _expected(5, 1)
        )
        route = next(
            item for item in result.routes if (item.source, item.target) == (0, 4)
        )
        self.assertEqual(route.path, (0, 1, 2, 3, 4))
        with self.assertRaisesRegex(ValueError, "more than one fabric link"):
            validate_distributed_alltoall(replace(result, allow_relay=False))
        unreachable = replace(
            topology,
            links=tuple(
                link for link in topology.links if (link.source, link.target) != (3, 0)
            ),
        )
        with self.assertRaisesRegex(ValueError, "no fabric route"):
            compile_distributed_alltoall(unreachable, hosts, allow_relay=True)

    def test_tampered_witnesses_and_unaccounted_transfers_are_rejected(self):
        topology, hosts = _fixture()
        result = compile_distributed_alltoall(topology, hosts)
        first, *remaining = result.routes
        broken = replace(first, rounds=(first.rounds[0] + 1,))
        with self.assertRaisesRegex(ValueError, "does not match the schedule"):
            validate_distributed_alltoall(replace(result, routes=(broken, *remaining)))
        with self.assertRaisesRegex(ValueError, "source order"):
            validate_distributed_alltoall(
                replace(result, routes=tuple(reversed(result.routes)))
            )
        extra = replace(
            result.plan,
            rounds=(*result.plan.rounds, (Transfer(Slot(0, 0), Slot(1, 99)),)),
        )
        with self.assertRaisesRegex(ValueError, "without witnesses"):
            validate_distributed_alltoall(replace(result, plan=extra))
        data = distributed_alltoall_document(result)
        with self.assertRaisesRegex(ValueError, "every off-diagonal lane"):
            read_distributed_alltoall(data | {"routes": data["routes"][1:]})
        with self.assertRaisesRegex(ValueError, "expected witness format"):
            read_distributed_alltoall(data | {"format": "invalid"})
        with self.assertRaisesRegex(ValueError, "route coordinate"):
            read_distributed_alltoall(
                data | {"routes": [data["routes"][0] | {"path": [False]}]}
            )
        with self.assertRaisesRegex(ValueError, "work item budget"):
            compile_distributed_alltoall(topology, hosts, max_work_items=2)
        with self.assertRaisesRegex(ValueError, "work item budget"):
            read_distributed_alltoall(data, max_work_items=2)

    @unittest.skipUnless(find_spec("z3"), "exact comparisons require z3-solver")
    def test_same_input_exact_comparison_for_dense_and_sparse_fabrics(self):
        sparse, hosts = _fixture()
        dense = Topology(
            4,
            tuple(
                Link(source, target)
                for source, target in product(range(4), repeat=2)
                if source != target
            ),
        )
        request = Request("alltoall", 1)
        for topology, optimum, pipelined in ((dense, 1, 1), (sparse, 5, 6)):
            with self.subTest(topology=topology):
                result = compile_distributed_alltoall(topology, hosts)
                exact = compile_plan(
                    topology, request, routing="exact", timeout_ms=2000
                )
                self.assertEqual(validate(exact).rounds, optimum)
                self.assertEqual(validate(result.plan).rounds, pipelined)
                self.assertEqual(
                    replay_plan(exact, _inputs(4, 1)).values,
                    replay_plan(result.plan, _inputs(4, 1)).values,
                )

    def test_cli_schedule_and_verified_witness_exports(self):
        def run(command, *args, stdin=None):
            return subprocess.run(
                [sys.executable, "-m", "commscheduler", command, *args],
                cwd=_REPO,
                input=stdin,
                capture_output=True,
                text=True,
                check=True,
            )

        arguments = ("--topology", _TOPOLOGY, "--hierarchy", _HOSTS)
        schedule = run("plan-distributed-alltoall", *arguments)
        self.assertEqual(validate(read_plan(json.loads(schedule.stdout))).rounds, 6)
        with TemporaryDirectory() as directory:
            template = compile_plan(Topology.preset("line", 2), Request("alltoall", 1))
            template_file = Path(directory) / "local.json"
            template_file.write_text(json.dumps(plan_document(template)))
            bundle = run(
                "plan-distributed-alltoall",
                *arguments,
                "--local-template",
                str(template_file),
                "--format",
                "witness",
            )
            checked = run("check-distributed", "-", stdin=bundle.stdout)
            self.assertEqual(json.loads(checked.stdout)["routes"], 12)
            extracted = run(
                "check-distributed", "-", "--format", "schedule", stdin=bundle.stdout
            )
            self.assertEqual(
                json.loads(extracted.stdout), json.loads(bundle.stdout)["plan"]
            )
