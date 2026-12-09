import json
import subprocess
import sys
import unittest
from collections import defaultdict
from dataclasses import replace
from functools import cache
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from commscheduler import (
    CapacityGroup,
    CatalogQuery,
    HierarchicalSearchError,
    Link,
    RankGroup,
    Request,
    Slot,
    Topology,
    Transfer,
    compile_exact_hierarchical_reduction,
    compile_hierarchical_plan,
    compile_plan,
    export_commscheduler_xml,
    read_commscheduler_xml,
    replay_plan,
    replay_runtime_message,
    validate,
    validate_hierarchical_reduction,
)
from commscheduler.exact import _ExactUnproved
from commscheduler.hierarchical_exact import _HostedEncoding
from commscheduler.io import read_plan, read_topology

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
TOPOLOGY = EXAMPLES / "hierarchy-shared-rails-topology.json"
GROUPS = EXAMPLES / "hierarchy-two-groups.json"


def shared_rails():
    groups = (RankGroup(0, (0, 1)), RankGroup(2, (2, 3)))
    return read_topology(json.loads(TOPOLOGY.read_text())), groups


def wide_rails(width):
    ranks = 2 * width
    groups = (
        RankGroup(0, tuple(range(width))),
        RankGroup(width, tuple(range(width, ranks))),
    )
    topology = Topology(
        ranks,
        tuple(
            Link(source, target, 1)
            for source in range(ranks)
            for target in range(ranks)
            if source != target
            and (source // width == target // width or source % width == target % width)
        ),
    )
    return topology, groups


def enumerate_single_lane(topology, horizon):
    """Exhaust reachable rounds for two two-rank hosts using contributor masks."""
    local_complete = (3, 3, 12, 12)
    possible = (1, 2, 4, 8, 3, 12, 15)
    edges = tuple((link.source, link.target) for link in topology.links)
    caps = tuple(link.capacity for link in topology.links) + tuple(
        group.capacity for group in topology.capacity_groups
    )
    resources = tuple(
        (edge,)
        + tuple(
            len(edges) + g
            for g, group in enumerate(topology.capacity_groups)
            if pair in group.links
        )
        for edge, pair in enumerate(edges)
    )

    @cache
    def transitions(state):
        options = defaultdict(list)
        for index, (source, target) in enumerate(edges):
            fabric = local_complete[source] != local_complete[target]
            for mask in possible:
                flag = 1 << mask
                if (
                    state[source] & flag
                    and not state[target] & flag
                    and (not fabric or mask in (3, 12, 15))
                ):
                    options[target, flag].append((resources[index], int(fabric)))
        for rank, have in enumerate(state):
            own = local_complete[rank]
            first, second = (1, 2) if own == 3 else (4, 8)
            for left, right, combined in ((first, second, own), (3, 12, 15)):
                if (
                    have & (1 << left)
                    and have & (1 << right)
                    and not have & (1 << combined)
                ):
                    options[rank, 1 << combined].append(((), 0))
        targets = tuple(options.items())
        next_state, usage, results = list(state), [0] * len(caps), {}

        def visit(index, cost):
            if index == len(targets):
                key = tuple(next_state)
                results[key] = min(cost, results.get(key, cost))
                return
            (rank, flag), producers = targets[index]
            visit(index + 1, cost)
            next_state[rank] |= flag
            for used, fabric in producers:
                if all(usage[slot] < caps[slot] for slot in used):
                    for slot in used:
                        usage[slot] += 1
                    visit(index + 1, cost + fabric)
                    for slot in used:
                        usage[slot] -= 1
            next_state[rank] ^= flag

        visit(0, 0)
        return results

    states = {tuple(1 << (1 << rank) for rank in range(4)): 0}
    optimal = []
    for _ in range(horizon):
        following = {}
        for state, cost in states.items():
            for new, transfers in transitions(state).items():
                total = cost + transfers
                following[new] = min(total, following.get(new, total))
        states = following
        optimal.append(
            min(
                (
                    cost
                    for state, cost in states.items()
                    if all(have & (1 << 15) for have in state)
                ),
                default=None,
            )
        )
    return tuple(optimal)


@unittest.skipUnless(find_spec("z3"), "exact hierarchical synthesis requires z3-solver")
class ExactHierarchyTests(unittest.TestCase):
    def test_independent_tradeoff_with_real_shared_port(self):
        topology, groups = shared_rails()
        request = Request("allreduce", 1)
        fixed = compile_hierarchical_plan(topology, request, groups)
        self.assertEqual(len(fixed.rounds), 6)
        self.assertEqual(enumerate_single_lane(topology, 5), (None, None, None, 4, 2))
        result = compile_exact_hierarchical_reduction(
            topology, request, groups, max_rounds=5
        )
        self.assertEqual(
            (result.status, len(result.plan.rounds), result.fabric_lower_bound),
            ("optimal", 4, 4),
        )
        capped = compile_exact_hierarchical_reduction(
            topology, request, groups, max_rounds=5, max_fabric_transfers=2
        )
        self.assertEqual(
            (capped.status, len(capped.plan.rounds), len(capped.handoffs)),
            ("optimal", 5, 2),
        )
        self.assertEqual(
            result.handoffs, validate_hierarchical_reduction(result.plan, groups)
        )
        self.assertEqual(
            capped.handoffs, validate_hierarchical_reduction(capped.plan, groups)
        )
        for horizon, cap in ((3, None), (4, 2), (5, 1)):
            with (
                self.subTest(horizon=horizon, cap=cap),
                self.assertRaises(HierarchicalSearchError) as stopped,
            ):
                compile_exact_hierarchical_reduction(
                    topology,
                    request,
                    groups,
                    max_rounds=horizon,
                    max_fabric_transfers=cap,
                )
            self.assertEqual(stopped.exception.reason, "infeasible")
        self.assertEqual(
            {(handoff.source, handoff.target) for handoff in result.handoffs},
            {(0, 2), (1, 3), (2, 0), (3, 1)},
        )

    def test_shared_fabric_group_changes_optimal_round_count(self):
        topology, groups = shared_rails()
        outlet = CapacityGroup("shared-left-outbound-rails", 1, ((0, 2), (1, 3)))
        narrower = replace(
            topology, capacity_groups=(*topology.capacity_groups, outlet)
        )
        self.assertEqual(
            enumerate_single_lane(narrower, 5), (None, None, None, None, 2)
        )
        result = compile_exact_hierarchical_reduction(
            narrower, Request("allreduce", 1), groups, max_rounds=5
        )
        self.assertEqual((len(result.plan.rounds), len(result.handoffs)), (5, 2))

    def test_host_composition_solves_where_general_provenance_exceeds_model_limit(self):
        topology, groups = wide_rails(4)
        request = Request("allreduce", 1)
        with self.assertRaisesRegex(ValueError, "model exceeds"):
            compile_plan(topology, request, routing="exact", max_rounds=6)
        result = compile_exact_hierarchical_reduction(
            topology, request, groups, max_rounds=6
        )
        self.assertEqual((result.status, len(result.plan.rounds)), ("optimal", 4))
        payloads = tuple((rank,) for rank in range(topology.ranks))
        self.assertEqual(replay_plan(result.plan, payloads).values, ((28,),) * 8)

    def test_sharded_sums_numerical_and_xml_origins(self):
        topology, groups = shared_rails()
        for kind, chunks, expected in (("allreduce", 2, 5), ("reduce-scatter", 1, 4)):
            with self.subTest(kind=kind):
                request = Request(kind, chunks)
                result = compile_exact_hierarchical_reduction(
                    topology, request, groups, max_rounds=6
                )
                self.assertEqual(
                    (len(result.plan.rounds), len(result.handoffs)), (expected, 4)
                )
                self.assertLess(
                    len(result.plan.rounds),
                    len(compile_hierarchical_plan(topology, request, groups).rounds),
                )
                plan = result.plan
                lanes = request.input_count(4, 0)
                origin_host = (frozenset((0, 1)), frozenset((2, 3)))
                for hop in result.handoffs:
                    self.assertIn(
                        frozenset(hop.contributors), (*origin_host, frozenset(range(4)))
                    )
                data = tuple(
                    tuple(100 * rank + 3 * index for index in range(lanes))
                    for rank in range(4)
                )
                summed = tuple(map(sum, zip(*data, strict=True)))
                expected_outputs = (
                    (summed,) * 4
                    if kind == "allreduce"
                    else tuple((value,) for value in summed)
                )
                self.assertEqual(
                    tuple(map(tuple, replay_plan(plan, data).values)), expected_outputs
                )
                # Independently calculated flat buffers and original input offsets.
                width = 3
                flat_inputs = tuple(
                    tuple(value + q for value in row for q in range(width))
                    for row in data
                )
                query = CatalogQuery(
                    kind, 4, request.chunks * width, 4, topology=topology
                )
                replay = replay_runtime_message(
                    read_commscheduler_xml(export_commscheduler_xml(plan)), query, flat_inputs
                )
                for rank, output in enumerate(replay.values):
                    offsets = (
                        range(len(flat_inputs[rank]))
                        if kind == "allreduce"
                        else range(rank * width, (rank + 1) * width)
                    )
                    self.assertEqual(
                        output,
                        tuple(
                            sum(row[index] for row in flat_inputs) for index in offsets
                        ),
                    )
                    self.assertEqual(
                        replay.origins[rank],
                        tuple(
                            tuple(Slot(source, index) for source in range(4))
                            for index in offsets
                        ),
                    )

    def test_multi_host_aggregation_and_budget_diagnostics(self):
        topology = Topology.preset("line", 3)
        groups = tuple(RankGroup(rank, (rank,)) for rank in range(3))
        request = Request("allreduce", 1)
        result = compile_exact_hierarchical_reduction(
            topology, request, groups, max_rounds=4
        )
        self.assertEqual((len(result.plan.rounds), len(result.handoffs)), (3, 4))
        core = (1, 0, (0, 1, 2))
        self.assertIn(
            core,
            [(hop.source, hop.target, hop.contributors) for hop in result.handoffs],
        )
        with self.assertRaisesRegex(
            HierarchicalSearchError, "work budget"
        ) as exhausted:
            compile_exact_hierarchical_reduction(
                topology, request, groups, max_rounds=4, max_work_items=2
            )
        self.assertEqual(exhausted.exception.reason, "work-limit")
        with self.assertRaises(HierarchicalSearchError) as disconnected:
            compile_exact_hierarchical_reduction(
                Topology(3, ()), request, groups, max_rounds=8
            )
        self.assertEqual(disconnected.exception.reason, "unreachable")
        alternated = (RankGroup(0, (0, 2)), RankGroup(1, (1, 3)))
        with self.assertRaisesRegex(
            HierarchicalSearchError, "no hierarchical schedule"
        ) as incomplete_hosts:
            compile_exact_hierarchical_reduction(
                Topology.preset("ring", 4), request, alternated, max_rounds=8
            )
        self.assertEqual(incomplete_hosts.exception.reason, "infeasible")

    def test_secondary_timeout_keeps_round_proof_without_claiming_fabric_minimum(self):
        topology, groups = shared_rails()
        witness = _HostedEncoding.witness

        def interrupt(encoding, rounds, *, max_fabric_transfers=None):
            if max_fabric_transfers is not None:
                raise _ExactUnproved("timeout", "test fabric timeout")
            return witness(encoding, rounds)

        with patch.object(_HostedEncoding, "witness", interrupt):
            result = compile_exact_hierarchical_reduction(
                topology, Request("allreduce", 1), groups, max_rounds=5
            )
        self.assertEqual(
            (result.status, result.stop_reason, len(result.plan.rounds)),
            ("fabric-unproved", "timeout", 4),
        )
        self.assertEqual((result.fabric_lower_bound, len(result.handoffs)), (2, 4))
        self.assertEqual(
            validate_hierarchical_reduction(result.plan, groups), result.handoffs
        )

    def test_hierarchy_trace_rejects_a_partial_host_transfer(self):
        topology, groups = shared_rails()
        result = compile_exact_hierarchical_reduction(
            topology, Request("allreduce", 1), groups, max_rounds=5
        )
        plan = result.plan
        partial = Transfer(Slot(0, 0), Slot(2, 100))
        extra = replace(plan, rounds=(*plan.rounds, (partial,)))
        validate(extra)
        with self.assertRaisesRegex(ValueError, "partial host sum"):
            validate_hierarchical_reduction(extra, groups)

    def test_cli_plan_report_and_independent_check(self):
        command = [sys.executable, "-m", "commscheduler"]
        options = [
            "plan-hierarchical",
            "allreduce",
            "--topology",
            str(TOPOLOGY),
            "--hierarchy",
            str(GROUPS),
        ]

        def run(args, check=True):
            return subprocess.run(
                [*command, *args], check=check, text=True, capture_output=True
            )

        report = json.loads(
            run(
                [
                    *options,
                    "--routing",
                    "exact",
                    "--max-rounds",
                    "6",
                    "--max-fabric-transfers",
                    "2",
                    "--format",
                    "report",
                ]
            ).stdout
        )
        self.assertEqual(
            (
                report["minimum_rounds"],
                report["fabric_lower_bound"],
                report["fabric_upper_bound"],
            ),
            (5, 2, 2),
        )
        with TemporaryDirectory() as folder:
            path = Path(folder) / "schedule.json"
            run([*options, "--routing", "exact", "--max-rounds", "6", "-o", str(path)])
            self.assertEqual(len(read_plan(json.loads(path.read_text())).rounds), 4)
            report = json.loads(
                run(
                    ["check-hierarchical", str(path), "--hierarchy", str(GROUPS)]
                ).stdout
            )
            self.assertEqual((report["rounds"], report["fabric_transfers"]), (4, 4))
            original = path.read_bytes()
            failed = run(
                [
                    *options,
                    "--routing",
                    "exact",
                    "--max-rounds",
                    "4",
                    "--max-fabric-transfers",
                    "2",
                    "-o",
                    str(path),
                ],
                check=False,
            )
            self.assertIn("no hierarchical schedule", failed.stderr)
            self.assertEqual(path.read_bytes(), original)
        self.assertIn(
            "requires --max-rounds",
            run([*options, "--routing", "exact"], check=False).stderr,
        )
        self.assertIn(
            "require --routing exact",
            run([*options, "--max-rounds", "5"], check=False).stderr,
        )


if __name__ == "__main__":
    unittest.main()
