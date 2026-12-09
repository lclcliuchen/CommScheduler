import json
import subprocess
import sys
import unittest
from collections import defaultdict
from dataclasses import replace
from graphlib import TopologicalSorter
from importlib.util import find_spec
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from xml.etree import ElementTree

from test_hierarchical_exact import TOPOLOGY, shared_rails

from commscheduler import (
    CapacityGroup,
    CatalogQuery,
    FusedReductionError,
    FusedReductionTrace,
    Link,
    ReceiveReduce,
    Request,
    Slot,
    Topology,
    compile_fused_reduction,
    compile_plan,
    expand_fused_reduction,
    export_fused_reduction_xml,
    fused_reduction_document,
    read_fused_reduction,
    read_commscheduler_xml,
    replay_plan,
    replay_runtime_message,
    validate_fused_reduction,
)
from commscheduler.exact import _ExactUnproved
from commscheduler.fused_exact import _FusedEncoding
from commscheduler.io import read_plan


def _lane_histories(topology, destinations, step_widths):
    # Enumerate one lane's origin masks and occupied resources. The tests use
    # unit-capacity links and groups, so a bit identifies each used resource.
    groups = topology.groups_by_link()
    group_bits = {
        group.name: 1 << (len(topology.links) + i)
        for i, group in enumerate(topology.capacity_groups)
    }
    edges = [[] for _ in range(topology.ranks)]
    for index, link in enumerate(topology.links):
        assert link.capacity == 1
        resources = 1 << index
        for group in groups[link.source, link.target]:
            assert group.capacity == 1
            resources |= group_bits[group.name]
        edges[link.target].append((link.source, resources))
    stride = len(topology.links) + len(group_bits)
    states = {tuple(1 << rank for rank in range(topology.ranks)): {0}}
    wire_offset = 0
    for width in step_widths:
        next_states = defaultdict(set)
        for state, history in states.items():
            choices = [
                (
                    (local, 0),
                    *(
                        (local | state[source], mask << (wire_round * stride))
                        for source, mask in edges[rank]
                        if not local & state[source]
                        for wire_round in range(wire_offset, wire_offset + width)
                    ),
                )
                for rank, local in enumerate(state)
            ]
            for events in product(*choices):
                used = 0
                for _, resources in events:
                    if used & resources:
                        break
                    used |= resources
                else:
                    after = tuple(mask for mask, _ in events)
                    next_states[after].update(earlier | used for earlier in history)
        states = next_states
        wire_offset += width
    full = (1 << topology.ranks) - 1
    footprints = sorted(
        {
            history
            for state, history_set in states.items()
            if all(state[rank] == full for rank in destinations)
            for history in history_set
        },
        key=int.bit_count,
    )
    minimal = []
    for footprint in footprints:
        if all(earlier & footprint != earlier for earlier in minimal):
            minimal.append(footprint)
    return tuple(minimal)


def enumerate_fused_feasibility(topology, output_lanes, horizon):
    return enumerate_fused_wire_feasibility(topology, output_lanes, (1,) * horizon)


def enumerate_fused_wire_feasibility(topology, output_lanes, step_widths):
    """Explore single-lane histories, then search for disjoint wire capacity use."""
    footprints = {
        destinations: _lane_histories(topology, destinations, step_widths)
        for destinations in set(output_lanes)
    }
    remaining = sorted(
        (footprints[destinations] for destinations in output_lanes), key=len
    )

    def cover(index, used):
        if index == len(remaining):
            return True
        return any(
            not footprint & used and cover(index + 1, used | footprint)
            for footprint in remaining[index]
        )

    return cover(0, 0)


def replay_fused_xml(document, data, width):
    """Audit raw send/RRC pairing, dependency order, FIFO limits and snapshots."""
    root = ElementTree.fromstring(document)
    assert root.attrib["proto"] == "Simple" and root.attrib["inplace"] == "0"
    layout, commands, parents = {}, {}, {}
    queues = defaultdict(lambda: ([], []))
    for gpu in root.findall("gpu"):
        rank = int(gpu.attrib["id"])
        layout[rank] = {
            name: int(gpu.attrib[f"{name}_chunks"]) * width for name in "ios"
        }
        for block in gpu.findall("tb"):
            channel, identifier = int(block.attrib["chan"]), int(block.attrib["id"])
            previous = None
            for instruction in block.findall("step"):
                cmd = instruction.attrib
                key = rank, identifier, int(cmd["s"])
                assert cmd["type"] in ("s", "r", "rrc", "cpy") and cmd["cnt"] == "1"
                parents[key] = {previous} if previous is not None else set()
                if int(cmd["depid"]) >= 0:
                    parents[key].add((rank, int(cmd["depid"]), int(cmd["deps"])))
                commands[key] = cmd
                previous = key
                if cmd["type"] == "s":
                    queues[channel, rank, int(block.attrib["send"])][0].append(key)
                elif cmd["type"] in ("r", "rrc"):
                    queues[channel, int(block.attrib["recv"]), rank][1].append(key)

    receive_from = {}
    for sends, receives in queues.values():
        assert (
            len({key[:2] for key in sends}) == len({key[:2] for key in receives}) == 1
        )
        for index, (send, receive) in enumerate(zip(sends, receives, strict=True)):
            parents[receive].add(send)
            if index >= 2:
                parents[send].add(receives[index - 2])
            receive_from[receive] = send
    contents = {}
    for rank, row in enumerate(data):
        assert len(row) == layout[rank]["i"]
        for offset, value in enumerate(row):
            contents[rank, "i", offset] = (value, frozenset(((rank, offset),)))

    def region(rank, cmd, field):
        storage = cmd[f"{field}buf"]
        offset = int(cmd[f"{field}off"]) * width
        assert 0 <= offset <= layout[rank][storage] - width
        return tuple((rank, storage, i) for i in range(offset, offset + width))

    ancestry, writers, delivered = {}, {}, {}
    for key in TopologicalSorter(parents).static_order():
        rank = key[0]
        cmd = commands[key]
        prior = parents[key].union(*(ancestry[parent] for parent in parents[key]))
        ancestry[key] = prior
        if cmd["type"] == "r":
            values = delivered[receive_from[key]]
        else:
            inputs = region(rank, cmd, "src")
            assert all(
                writers.get(address) in prior or address not in writers
                for address in inputs
            )
            values = tuple(contents[address] for address in inputs)
        if cmd["type"] == "s":
            delivered[key] = values
            continue
        if cmd["type"] == "rrc":
            wire = delivered[receive_from[key]]
            assert all(
                local.isdisjoint(remote)
                for (_, local), (_, remote) in zip(values, wire, strict=True)
            )
            values = tuple(
                (x + y, local | remote)
                for (x, local), (y, remote) in zip(values, wire, strict=True)
            )
        for address, value in zip(region(rank, cmd, "dst"), values, strict=True):
            assert address not in contents and address[1] != "i"
            contents[address] = value
            writers[address] = key
    return tuple(
        tuple(contents[rank, "o", offset] for offset in range(layout[rank]["o"]))
        for rank in range(len(data))
    )


@unittest.skipUnless(find_spec("z3"), "exact fused synthesis requires z3-solver")
class FusedReductionTests(unittest.TestCase):
    def test_enumeration_proves_minimum_steps_with_shared_capacity(self):
        topology, _ = shared_rails()
        cases = (("allreduce", 1, 2), ("allreduce", 2, 4), ("reduce-scatter", 1, 3))
        for kind, chunks, steps in cases:
            with self.subTest(kind=kind, chunks=chunks):
                destinations = (
                    (tuple(range(4)),) * chunks
                    if kind == "allreduce"
                    else tuple((rank,) for rank in range(4))
                )
                self.assertFalse(
                    enumerate_fused_feasibility(topology, destinations, steps - 1)
                )
                self.assertTrue(
                    enumerate_fused_feasibility(topology, destinations, steps)
                )
                request = Request(kind, chunks)
                with self.assertRaises(FusedReductionError) as limited:
                    compile_fused_reduction(topology, request, max_steps=steps - 1)
                self.assertEqual(limited.exception.reason, "infeasible")
                trace = compile_fused_reduction(topology, request, max_steps=steps + 1)
                self.assertEqual(len(trace.steps), steps)
                self.assertEqual(
                    dict(validate_fused_reduction(trace).capacity_group_peaks)[
                        "rank-zero-port"
                    ],
                    1,
                )

    def test_distinct_buffers_preserve_snapshot_with_real_receive_reduce_operations(
        self,
    ):
        topology, _ = shared_rails()
        for kind, chunks in (("allreduce", 1), ("allreduce", 2), ("reduce-scatter", 1)):
            with self.subTest(kind=kind, chunks=chunks):
                request = Request(kind, chunks)
                trace = compile_fused_reduction(topology, request, max_steps=5)
                restored = read_fused_reduction(fused_reduction_document(trace))
                self.assertEqual(restored, trace)
                plan = expand_fused_reduction(trace)
                self.assertEqual(len(plan.rounds), 2 * len(trace.steps))
                width = 3
                data = tuple(
                    tuple(
                        100 * rank + i
                        for i in range(width * request.input_count(4, rank))
                    )
                    for rank in range(4)
                )
                document = export_fused_reduction_xml(trace, channels=2)
                xml = ElementTree.fromstring(document)
                fused = xml.findall(".//step[@type='rrc']")
                self.assertEqual(len(fused), validate_fused_reduction(trace).transfers)
                self.assertTrue(all(op.attrib["dstbuf"] in "so" for op in fused))
                self.assertEqual(len(fused), len(xml.findall(".//step[@type='s']")))
                self.assertEqual(xml.findall(".//step[@type='re']"), [])
                query = CatalogQuery(kind, 4, chunks * width, 4, topology=topology)
                result = replay_runtime_message(read_commscheduler_xml(document), query, data)
                independent = replay_fused_xml(document, data, width)
                for rank, row in enumerate(result.values):
                    offsets = (
                        range(len(data[rank]))
                        if kind == "allreduce"
                        else range(rank * width, (rank + 1) * width)
                    )
                    expected_origins = tuple(
                        tuple(Slot(source, index) for source in range(4))
                        for index in offsets
                    )
                    self.assertEqual(
                        row,
                        tuple(
                            sum(source[offset] for source in data) for offset in offsets
                        ),
                    )
                    self.assertEqual(result.origins[rank], expected_origins)
                    self.assertEqual(
                        independent[rank],
                        tuple(
                            (
                                value,
                                frozenset((slot.rank, slot.index) for slot in origins),
                            )
                            for value, origins in zip(
                                row, expected_origins, strict=True
                            )
                        ),
                    )
                for phase in range(width):
                    scalar = tuple(row[phase::width] for row in data)
                    self.assertEqual(
                        replay_plan(plan, scalar).values,
                        tuple(row[phase::width] for row in result.values),
                    )

    def test_model_limits_unreachable_and_portable_fallback(self):
        triangle = Topology.preset("ring", 3)
        request = Request("allreduce", 1)
        self.assertFalse(enumerate_fused_feasibility(triangle, ((0, 1, 2),), 6))
        with self.assertRaises(FusedReductionError) as impossible:
            compile_fused_reduction(triangle, request, max_steps=6)
        self.assertEqual(impossible.exception.reason, "infeasible")
        self.assertEqual(
            replay_plan(compile_plan(triangle, request), ((2,), (3,), (5,))).values,
            ((10,),) * 3,
        )
        with self.assertRaises(FusedReductionError) as unreachable:
            compile_fused_reduction(Topology(3, ()), request, max_steps=6)
        self.assertEqual(unreachable.exception.reason, "unreachable")
        with self.assertRaises(FusedReductionError) as work:
            compile_fused_reduction(triangle, request, max_steps=6, max_work_items=10)
        self.assertEqual(work.exception.reason, "work-limit")
        with (
            patch.object(
                _FusedEncoding,
                "witness",
                side_effect=_ExactUnproved("timeout", "injected timeout"),
            ),
            self.assertRaises(FusedReductionError) as interrupted,
        ):
            compile_fused_reduction(triangle, request, max_steps=6)
        self.assertEqual(interrupted.exception.reason, "timeout")

    def test_cli_checks_trace_and_exports_two_equivalent_forms(self):
        def run(*args, check=True):
            return subprocess.run(
                [sys.executable, "-m", "commscheduler", *args],
                check=check,
                text=True,
                capture_output=True,
            )

        with TemporaryDirectory() as scratch:
            path = Path(scratch) / "trace.json"
            cmd = ("plan-fused", "allreduce", "--topology", str(TOPOLOGY))
            run(*cmd, "--max-steps", "3", "-o", str(path))
            report = json.loads(run("check-fused", str(path)).stdout)
            self.assertEqual((report["steps"], report["transfers"]), (2, 8))
            regular = read_plan(
                json.loads(
                    run("export-fused", str(path), "--format", "schedule").stdout
                )
            )
            self.assertEqual(len(regular.rounds), 4)
            xml = run("export-fused", str(path), "--channels", "2").stdout
            self.assertEqual(
                len(ElementTree.fromstring(xml).findall(".//step[@type='rrc']")), 8
            )
            original = path.read_bytes()
            failed = run(*cmd, "--max-steps", "1", "-o", str(path), check=False)
            self.assertIn("at least 2 steps", failed.stderr)
            self.assertEqual(path.read_bytes(), original)
            failed = run(
                "export-fused",
                str(path),
                "--format",
                "schedule",
                "--channels",
                "2",
                check=False,
            )
            self.assertIn("require --format commscheduler-xml", failed.stderr)


class FusedValidationTests(unittest.TestCase):
    def setUp(self):
        self.topology = Topology.preset("complete", 2)
        self.first = ReceiveReduce(0, Slot(1, 0), Slot(0, 0), Slot(0, 1))
        self.second = ReceiveReduce(0, Slot(0, 0), Slot(1, 0), Slot(1, 1))
        self.trace = FusedReductionTrace(
            self.topology,
            Request("allreduce", 1),
            ((self.first, self.second),),
            ((1,), (1,)),
        )

    def test_rejects_future_stale_overlap_and_duplicate_receives(self):
        with self.assertRaisesRegex(ValueError, "step-start accumulators"):
            validate_fused_reduction(
                replace(
                    self.trace,
                    steps=(
                        (self.first, replace(self.second, source=self.first.target)),
                    ),
                )
            )
        with self.assertRaisesRegex(ValueError, "one fresh write"):
            validate_fused_reduction(
                replace(
                    self.trace,
                    steps=(
                        (
                            self.first,
                            replace(self.first, target=Slot(0, 2)),
                            self.second,
                        ),
                    ),
                )
            )
        doubled = ReceiveReduce(0, self.second.target, self.first.target, Slot(0, 2))
        with self.assertRaisesRegex(ValueError, "contributor twice"):
            validate_fused_reduction(
                replace(self.trace, steps=(*self.trace.steps, (doubled,)))
            )
        with self.assertRaisesRegex(ValueError, "incorrect collective provenance"):
            validate_fused_reduction(replace(self.trace, outputs=((0,), (1,))))
        with self.assertRaisesRegex(ValueError, "exceeds its work budget"):
            validate_fused_reduction(self.trace, max_work_items=1)

    def test_capacity_rejection_and_singleton_copy(self):
        limited = replace(
            self.topology,
            capacity_groups=(CapacityGroup("half-duplex", 1, ((0, 1), (1, 0))),),
        )
        with self.assertRaisesRegex(ValueError, "exceeds capacity group"):
            export_fused_reduction_xml(replace(self.trace, topology=limited))
        busy = ReceiveReduce(1, Slot(1, 1), Slot(0, 1), Slot(0, 3))
        other = ReceiveReduce(0, Slot(1, 0), Slot(0, 0), Slot(0, 2))
        with self.assertRaisesRegex(ValueError, "directed link capacity"):
            validate_fused_reduction(
                FusedReductionTrace(
                    self.topology,
                    Request("allreduce", 2),
                    ((other, busy),),
                    ((2, 3), (0, 1)),
                )
            )
        missing = Topology(2, (Link(0, 1, 1),))
        with self.assertRaisesRegex(ValueError, "unavailable directed link"):
            validate_fused_reduction(replace(self.trace, topology=missing))
        single = compile_fused_reduction(
            Topology(1, ()), Request("allreduce", 2), max_steps=0
        )
        self.assertEqual(single.steps, ())
        xml = export_fused_reduction_xml(single)
        self.assertEqual(
            len(ElementTree.fromstring(xml).findall(".//step[@type='cpy']")), 2
        )
        self.assertEqual(replay_fused_xml(xml, ((4, 9),), 1)[0][0][0], 4)


if __name__ == "__main__":
    unittest.main()
