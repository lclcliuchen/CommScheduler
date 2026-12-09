import json
import subprocess
import sys
import unittest
from collections import Counter
from dataclasses import replace
from importlib.util import find_spec
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from test_fused_reduction import replay_fused_xml
from test_hierarchical_exact import GROUPS, TOPOLOGY, shared_rails

from commscheduler import (
    CatalogQuery,
    FusedReductionError,
    FusedReductionTrace,
    Link,
    RankGroup,
    ReceiveCopy,
    ReceiveReduce,
    Request,
    Slot,
    Topology,
    compile_fused_reduction,
    expand_fused_reduction,
    export_fused_reduction_xml,
    fused_reduction_document,
    read_fused_reduction,
    read_commscheduler_xml,
    replay_plan,
    replay_runtime_message,
    validate_fused_reduction,
)


def _hosted_trace():
    topology, hosts = shared_rails()
    local = tuple(
        ReceiveReduce(0, Slot(rank ^ 1, 0), Slot(rank, 0), Slot(rank, 1))
        for rank in range(4)
    )
    exchange = (
        ReceiveReduce(0, Slot(2, 1), Slot(0, 1), Slot(0, 2)),
        ReceiveReduce(0, Slot(0, 1), Slot(2, 1), Slot(2, 2)),
    )
    result = (
        ReceiveCopy(0, Slot(0, 2), Slot(1, 2)),
        ReceiveCopy(0, Slot(2, 2), Slot(3, 2)),
    )
    return FusedReductionTrace(
        topology,
        Request("allreduce", 1),
        (local, exchange, result),
        ((2,),) * 4,
        hosts,
        2,
    )


def _three_host_line():
    edges = ((0, 1), (2, 3), (4, 5), (0, 2), (2, 4))
    topology = Topology(
        6,
        tuple(
            link
            for left, right in edges
            for link in (Link(left, right, 1), Link(right, left, 1))
        ),
    )
    return topology, tuple(
        RankGroup(leader, (leader, leader + 1)) for leader in (0, 2, 4)
    )


def enumerate_hosted_allreduce(topology, hosts, steps, fabric_cap):
    """Enumerate complete one-chunk histories with independent set provenance."""
    full = frozenset(range(topology.ranks))
    members = tuple(frozenset(host.members) for host in hosts)
    ownership = {rank: group for group in members for rank in group}
    into = {}
    for link in topology.links:
        into.setdefault(link.target, []).append(link.source)

    def whole(origins):
        return all(not origins & group or group <= origins for group in members)

    states = {tuple(frozenset((rank,)) for rank in range(topology.ranks)): 0}
    for _ in range(steps):
        following = {}
        for state, used in states.items():
            choices = []
            for target, local in enumerate(state):
                candidates = [(local, None, 0)]
                for source in into.get(target, ()):
                    incoming = state[source]
                    cross_host = ownership[source] != ownership[target]
                    if cross_host and not whole(incoming):
                        continue
                    union = local | incoming
                    if (incoming == full and local != full) or (
                        not local & incoming
                        and (
                            union <= ownership[target]
                            or (whole(local) and whole(incoming))
                        )
                    ):
                        candidates.append((union, (source, target), int(cross_host)))
                choices.append(candidates)
            for actions in product(*choices):
                fabric = used + sum(cross for _, _, cross in actions)
                if fabric > fabric_cap:
                    continue
                links = Counter(edge for _, edge, _ in actions if edge is not None)
                if any(
                    sum(links[edge] for edge in group.links) > group.capacity
                    for group in topology.capacity_groups
                ):
                    continue
                found = tuple(origins for origins, _, _ in actions)
                following[found] = min(fabric, following.get(found, fabric))
        states = following
    return (full,) * topology.ranks in states


class HostedFusedTraceTests(unittest.TestCase):
    def test_gateway_results_copy_without_double_addition(self):
        trace = _hosted_trace()
        document = fused_reduction_document(trace)
        self.assertEqual(document["steps"][2][0]["kind"], "copy")
        self.assertEqual(document["max_fabric_transfers"], 2)
        self.assertEqual(read_fused_reduction(document), trace)
        stats = validate_fused_reduction(trace)
        self.assertEqual(
            (stats.steps, stats.wire_rounds, stats.fabric_transfers), (3, 3, 2)
        )

        portable = expand_fused_reduction(trace)
        self.assertEqual(len(portable.rounds), 5)
        self.assertEqual(
            replay_plan(portable, ((2,), (3,), (5,), (7,))).values, ((17,),) * 4
        )
        xml = export_fused_reduction_xml(trace)
        root = ElementTree.fromstring(xml)
        self.assertEqual(len(root.findall(".//step[@type='rrc']")), 6)
        self.assertEqual(len(root.findall(".//step[@type='r']")), 2)
        values = ((2, 7), (3, 11), (5, 13), (7, 17))
        program = read_commscheduler_xml(xml)
        replay = replay_runtime_message(
            program, CatalogQuery("allreduce", 4, 2, 4), values
        )
        self.assertEqual(replay.values, ((17, 48),) * 4)
        independent = replay_fused_xml(xml, values, 2)
        expected = tuple(
            (value, frozenset((rank, index) for rank in range(4)))
            for index, value in enumerate((17, 48))
        )
        self.assertEqual(independent, (expected,) * 4)

    def test_fabric_requires_complete_partial_sums_on_both_sides(self):
        trace = _hosted_trace()
        individual = ReceiveReduce(0, Slot(0, 0), Slot(2, 0), Slot(2, 1))
        with self.assertRaisesRegex(
            ValueError, "incomplete host sum across the fabric"
        ):
            validate_fused_reduction(replace(trace, steps=((individual,),)))

        first_host = trace.steps[0][:2]
        merge_into_partial = ReceiveReduce(0, Slot(0, 1), Slot(2, 0), Slot(2, 1))
        with self.assertRaisesRegex(ValueError, "combines incomplete host sums"):
            validate_fused_reduction(
                replace(trace, steps=(first_host, (merge_into_partial,)))
            )

    def test_copy_scope_and_fabric_transfer_bound_are_enforced(self):
        trace = _hosted_trace()
        partial = ReceiveCopy(0, Slot(0, 1), Slot(1, 2))
        with self.assertRaisesRegex(ValueError, "must copy a complete result"):
            validate_fused_reduction(replace(trace, steps=(trace.steps[0], (partial,))))
        with self.assertRaisesRegex(ValueError, "explicit host partition"):
            replace(trace, hosts=(), max_fabric_transfers=None)
        with self.assertRaisesRegex(ValueError, "exceeds its fabric transfer bound"):
            export_fused_reduction_xml(replace(trace, max_fabric_transfers=1))


@unittest.skipUnless(find_spec("z3"), "hosted fused synthesis requires z3-solver")
class HostedFusedSynthesisTests(unittest.TestCase):
    def test_three_hosts_relay_complete_sums_over_a_noncomplete_fabric(self):
        topology, hosts = _three_host_line()
        self.assertFalse(enumerate_hosted_allreduce(topology, hosts, 4, 4))
        self.assertFalse(enumerate_hosted_allreduce(topology, hosts, 6, 3))
        self.assertTrue(enumerate_hosted_allreduce(topology, hosts, 5, 4))
        trace = compile_fused_reduction(
            topology,
            Request("allreduce", 1),
            max_steps=6,
            hosts=hosts,
            max_fabric_transfers=4,
        )
        stats = validate_fused_reduction(trace)
        self.assertEqual(
            (stats.steps, stats.wire_rounds, stats.fabric_transfers), (5, 5, 4)
        )
        values = tuple((rank,) for rank in range(6))
        self.assertEqual(
            replay_plan(expand_fused_reduction(trace), values).values, ((15,),) * 6
        )
        native = replay_fused_xml(export_fused_reduction_xml(trace), values, 1)
        expected = ((15, frozenset((source, 0) for source in range(6))),)
        self.assertEqual(native, (expected,) * 6)

    def test_cli_checks_host_and_fabric_metadata_before_export(self):
        def run(*arguments, check=True):
            return subprocess.run(
                [sys.executable, "-m", "commscheduler", *arguments],
                check=check,
                capture_output=True,
                text=True,
            )

        call = (
            "plan-fused",
            "allreduce",
            "--topology",
            str(TOPOLOGY),
            "--max-steps",
            "3",
        )
        failed = run(*call, "--max-fabric-transfers", "2", check=False)
        self.assertIn("explicit host partition", failed.stderr)
        invalid_input = run(
            "plan-fused",
            "allreduce",
            "--topology",
            "-",
            "--hierarchy",
            "-",
            "--max-steps",
            "3",
            check=False,
        )
        self.assertIn("only one input document", invalid_input.stderr)
        with TemporaryDirectory() as folder:
            trace = Path(folder) / "hosted.json"
            run(
                *call,
                "--hierarchy",
                str(GROUPS),
                "--max-fabric-transfers",
                "2",
                "-o",
                str(trace),
            )
            report = json.loads(run("check-fused", str(trace)).stdout)
            self.assertEqual((report["steps"], report["fabric_transfers"]), (3, 2))
            xml = ElementTree.fromstring(run("export-fused", str(trace)).stdout)
            self.assertEqual(len(xml.findall(".//step[@type='r']")), 2)
            changed = json.loads(trace.read_text())
            changed["max_fabric_transfers"] = 1
            trace.write_text(json.dumps(changed))
            failed = run("export-fused", str(trace), check=False)
            self.assertIn("exceeds its fabric transfer bound", failed.stderr)

    def test_exact_fabric_bound_preserves_a_three_step_exchange(self):
        topology, hosts = shared_rails()
        request = Request("allreduce", 1)
        unpartitioned = compile_fused_reduction(topology, request, max_steps=2)
        self.assertIsNone(validate_fused_reduction(unpartitioned).fabric_transfers)
        for steps, cap, feasible in (
            (2, 2, False),
            (3, 1, False),
            (3, 2, True),
            (2, 4, True),
        ):
            with self.subTest(steps=steps, cap=cap):
                self.assertEqual(
                    enumerate_hosted_allreduce(topology, hosts, steps, cap), feasible
                )
                if feasible:
                    trace = compile_fused_reduction(
                        topology,
                        request,
                        max_steps=steps,
                        hosts=hosts,
                        max_fabric_transfers=cap,
                    )
                    stats = validate_fused_reduction(trace)
                    self.assertEqual(stats.steps, steps)
                    self.assertEqual(stats.fabric_transfers, cap)
                else:
                    with self.assertRaises(FusedReductionError) as rejected:
                        compile_fused_reduction(
                            topology,
                            request,
                            max_steps=steps,
                            hosts=hosts,
                            max_fabric_transfers=cap,
                        )
                    self.assertEqual(rejected.exception.reason, "infeasible")
        trace = compile_fused_reduction(
            topology, request, max_steps=4, hosts=hosts, max_fabric_transfers=2
        )
        copies = [
            operation
            for step in trace.steps
            for operation in step
            if isinstance(operation, ReceiveCopy)
        ]
        self.assertEqual(len(copies), 2)
        self.assertEqual(validate_fused_reduction(trace).transfers, 6)
        self.assertEqual(len(expand_fused_reduction(trace).rounds), 5)

    def test_wire_round_packing_and_host_cap_work_together_for_two_chunks(self):
        topology, hosts = shared_rails()
        request = Request("allreduce", 2)
        self.assertFalse(enumerate_hosted_allreduce(topology, hosts, 2, 3))
        with self.assertRaisesRegex(FusedReductionError, "4 fabric transfers"):
            compile_fused_reduction(
                topology,
                request,
                max_steps=2,
                max_wire_rounds=6,
                hosts=hosts,
                max_fabric_transfers=4,
            )
        trace = compile_fused_reduction(
            topology,
            request,
            max_steps=5,
            max_wire_rounds=6,
            hosts=hosts,
            max_fabric_transfers=4,
        )
        stats = validate_fused_reduction(trace)
        self.assertEqual(
            (stats.steps, stats.wire_rounds, stats.fabric_transfers), (3, 3, 4)
        )
        self.assertEqual(validate_fused_reduction(trace).transfers, 12)
        values = ((1, 2), (3, 10), (9, 11), (20, 17))
        expanded = expand_fused_reduction(trace)
        self.assertEqual(replay_plan(expanded, values).values, ((33, 40),) * 4)
        native = replay_fused_xml(export_fused_reduction_xml(trace), values, 1)
        for rank in range(4):
            self.assertEqual(tuple(value for value, _ in native[rank]), (33, 40))
            self.assertEqual(
                tuple(origins for _, origins in native[rank]),
                tuple(
                    frozenset((source, lane) for source in range(4))
                    for lane in range(2)
                ),
            )


if __name__ == "__main__":
    unittest.main()
