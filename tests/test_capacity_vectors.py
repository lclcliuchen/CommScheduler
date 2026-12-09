# Licensed under the MIT License.

"""Replay small directed fabrics against independent layout and load oracles."""

import json
import unittest
from collections import Counter
from pathlib import Path

from commscheduler import (
    CapacityGroup,
    Link,
    Request,
    Topology,
    Transfer,
    compile_plan,
    replay_plan,
    validate_with_capacity,
)


def layout(kind, ranks, chunks, root):
    # Every input lane has a unique positive value, including on rank zero.
    width = chunks * ranks if kind in ("reduce-scatter", "alltoall") else chunks
    inputs = [
        [rank * width + lane + 1 for lane in range(width)]
        if root is None or rank == root
        else []
        for rank in range(ranks)
    ]
    outputs = []
    for rank in range(ranks):
        section = slice(rank * chunks, (rank + 1) * chunks)
        if kind == "broadcast":
            expected = inputs[root]
        elif kind == "allgather":
            expected = [v for row in inputs for v in row]
        elif kind == "alltoall":
            expected = [v for row in inputs for v in row[section]]
        else:
            sums = [sum(column) for column in zip(*inputs, strict=True)]
            expected = sums[section] if kind == "reduce-scatter" else sums
        outputs.append(tuple(expected))
    return inputs, tuple(outputs)


def measure(loads, capacity):
    peak = max(loads, default=0)
    return {
        "capacity": capacity,
        "transfers": sum(loads),
        "peak": peak,
        "first_peak_round": loads.index(peak) if peak else None,
        "saturated_rounds": loads.count(capacity),
    }


class FabricVectors(unittest.TestCase):
    def test_layout_and_capacity(self):
        data = Path(__file__).with_name("capacity_vectors.jsonl")
        with data.open(encoding="utf-8") as stream:
            for line in stream:
                case = json.loads(line)
                with self.subTest(case=case["id"]):
                    self.check_fabric(case)

    def check_fabric(self, case):
        ranks, kind, chunks = case["ranks"], case["collective"], case["chunks"]
        root = case.get("root")
        links = tuple(Link(*args) for args in case["links"])
        groups = tuple(CapacityGroup(*args) for args in case["groups"])
        topology = Topology(ranks, links, groups)
        plan = compile_plan(topology, Request(kind, chunks, root))
        inputs, expected = layout(kind, ranks, chunks, root)
        self.assertEqual(replay_plan(plan, inputs).values, expected)
        stats, usage = validate_with_capacity(plan)
        rounds = [
            Counter(
                (op.source.rank, op.target.rank)
                for op in operations
                if isinstance(op, Transfer)
            )
            for operations in plan.rounds
        ]
        self.assertEqual(stats.transfers, sum(row.total() for row in rounds))
        expected_links = []
        for link in sorted(links):
            edge = (link.source, link.target)
            counts = [row[edge] for row in rounds]
            self.assertLessEqual(max(counts, default=0), link.capacity)
            expected_links.append(
                {
                    "source": link.source,
                    "target": link.target,
                    **measure(counts, link.capacity),
                }
            )
        self.assertEqual(usage["links"], expected_links)
        for group in topology.capacity_groups:
            counts = [sum(row[edge] for edge in group.links) for row in rounds]
            self.assertLessEqual(max(counts, default=0), group.capacity)
            self.assertEqual(
                usage["groups"][group.name], measure(counts, group.capacity)
            )
