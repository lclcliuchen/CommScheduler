import json
import unittest
from collections import Counter
from pathlib import Path

from commscheduler import (
    CapacityGroup,
    Link,
    RankGroup,
    Request,
    Slot,
    Topology,
    Transfer,
    compile_hierarchical_plan,
    compile_plan,
    export_commscheduler_xml,
    read_hierarchy,
    read_commscheduler_xml,
    replay_plan,
    replay_runtime_program,
    validate,
)
from commscheduler.io import plan_document, read_plan, read_topology

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
_GROUPS = (RankGroup(0, (0, 1)), RankGroup(2, (2, 3)))


def _alltoall_inputs(ranks, chunks):
    return tuple(
        tuple(
            100 * source + 10 * target + index
            for target in range(ranks)
            for index in range(chunks)
        )
        for source in range(ranks)
    )


def _oracle(ranks, chunks, inputs):
    origins = tuple(
        tuple(
            Slot(source, target * chunks + index)
            for source in range(ranks)
            for index in range(chunks)
        )
        for target in range(ranks)
    )
    values = tuple(
        tuple(inputs[slot.rank][slot.index] for slot in row) for row in origins
    )
    return values, tuple(tuple((slot,) for slot in row) for row in origins)


def _traffic(plan):
    return Counter(
        (op.source.rank, op.target.rank)
        for round_ in plan.rounds
        for op in round_
        if isinstance(op, Transfer)
    )


def _route(plan, source, destination, chunk=0):
    writers = {op.target: op.source for round_ in plan.rounds for op in round_}
    final_index = source * plan.request.chunks + chunk
    value = Slot(destination, plan.outputs[destination][final_index])
    path = [value.rank]
    while value in writers:
        value = writers[value]
        path.append(value.rank)
    return tuple(reversed(path))


class HierarchyAlltoallTests(unittest.TestCase):
    def assert_exchange(self, topology, groups, chunks, **options):
        request = Request("alltoall", chunks)
        plan = compile_hierarchical_plan(topology, request, groups, **options)
        self.assertEqual(read_plan(plan_document(plan)), plan)
        inputs = _alltoall_inputs(topology.ranks, chunks)
        outputs, origins = _oracle(topology.ranks, chunks, inputs)
        self.assertEqual(replay_plan(plan, inputs).values, outputs)
        parsed = read_commscheduler_xml(export_commscheduler_xml(plan, channels=2))
        replayed = replay_runtime_program(parsed, inputs)
        self.assertEqual(replayed.values, outputs)
        self.assertEqual(replayed.origins, origins)
        self.assertEqual(
            sum(items[3] for items in parsed.stats.traffic), validate(plan).transfers
        )
        return plan

    def test_remote_chunks_use_leaders_and_local_chunks_stay_inside_group(self):
        complete = Topology.preset("complete", 4)
        cross_edges = tuple(
            (link.source, link.target)
            for link in complete.links
            if link.source // 2 != link.target // 2
        )
        topology = Topology(
            4, complete.links, (CapacityGroup("fabric", 2, cross_edges),)
        )
        plan = self.assert_exchange(topology, _GROUPS, 2)
        traffic = _traffic(plan)
        self.assertEqual(
            {edge: traffic[edge] for edge in cross_edges if edge in traffic},
            {(0, 2): 8, (2, 0): 8},
        )
        # Per chunk, eight remote values cross one edge each. Four of them
        # gather one hop, four scatter one hop, and four local values move.
        self.assertEqual(sum(traffic.values()), 40)
        flat = compile_plan(topology, plan.request)
        self.assertEqual(validate(flat).transfers, 24)
        self.assertEqual(validate(plan).capacity_group_peaks, (("fabric", 2),))
        self.assertEqual(_route(plan, 1, 3, 1), (1, 0, 2, 3))
        self.assertEqual(_route(plan, 1, 0), (1, 0))
        self.assertEqual(_route(plan, 1, 1), (1,))

    def test_weighted_directed_gateways_and_overlapping_capacities(self):
        topology = read_topology(
            json.loads((_EXAMPLES / "hierarchy-directed-topology.json").read_text())
        )
        groups = read_hierarchy(
            json.loads((_EXAMPLES / "hierarchy-two-groups.json").read_text())
        )
        plan = self.assert_exchange(topology, groups, 2, fallback="error")
        traffic = _traffic(plan)
        self.assertEqual((traffic[1, 2], traffic[3, 0]), (8, 8))
        self.assertFalse(traffic[0, 2] or traffic[2, 0])
        self.assertEqual(
            validate(plan).capacity_group_peaks,
            (("fabric", 1), ("rank-one-uplink", 1)),
        )
        self.assertEqual(_route(plan, 0, 3), (0, 1, 2, 3))
        self.assertEqual(
            compile_hierarchical_plan(
                topology, plan.request, reversed(groups), fallback="error"
            ),
            plan,
        )

    def test_only_pairs_with_missing_group_paths_fall_back(self):
        edges = ((0, 1), (1, 0), (2, 3), (0, 2), (2, 0), (0, 3), (3, 0))
        topology = Topology(4, tuple(Link(*edge) for edge in edges))
        plan = self.assert_exchange(topology, _GROUPS, 1)
        self.assertEqual(_route(plan, 3, 0), (3, 0))
        self.assertEqual(_route(plan, 3, 2), (3, 0, 2))
        # The otherwise reachable 0->3 shortcut does not bypass its target
        # representative just because some other routes used fallback.
        self.assertEqual(_route(plan, 0, 3), (0, 2, 3))
        with self.assertRaisesRegex(
            ValueError, "rank 3 to rank 0 has no source-to-leader path"
        ):
            compile_hierarchical_plan(topology, plan.request, _GROUPS, fallback="error")

    def test_nonadjacent_groups_handoff_through_directed_transit_group(self):
        groups = (RankGroup(4, (4, 0)), RankGroup(1, (1, 3)), RankGroup(5, (5, 2)))
        intergroup = ((0, 3), (1, 2), (5, 4))
        local = ((4, 0), (0, 4), (1, 3), (3, 1), (5, 2), (2, 5))
        topology = Topology(
            6,
            tuple(Link(*edge) for edge in (*local, *intergroup)),
            (CapacityGroup("transit", 1, intergroup),),
        )
        plan = self.assert_exchange(topology, groups, 1, fallback="error")
        # Each directed group pair has four chunks. Three pairs cross one
        # group boundary and three cross two.
        traffic = _traffic(plan)
        self.assertEqual(sum(traffic[edge] for edge in intergroup), 36)
        self.assertEqual(_route(plan, 0, 2), (0, 4, 0, 3, 1, 2, 5, 2))
        self.assertEqual(validate(plan).capacity_group_peaks, (("transit", 1),))

    def test_global_disconnect_and_strict_leader_failure_are_explicit(self):
        topology = Topology(2, (Link(0, 1),))
        groups = (RankGroup(0, (0,)), RankGroup(1, (1,)))
        request = Request("alltoall", 1)
        with self.assertRaisesRegex(
            ValueError, "rank 1 cannot reach rank 0 on the directed topology"
        ):
            compile_hierarchical_plan(topology, request, groups)
        with self.assertRaisesRegex(ValueError, "has no leader-to-leader path"):
            compile_hierarchical_plan(topology, request, groups, fallback="error")
        with self.assertRaisesRegex(ValueError, "fallback must be"):
            compile_hierarchical_plan(topology, request, groups, fallback="skip")

    def test_single_rank_and_unequal_nonconsecutive_groups_preserve_order(self):
        one = self.assert_exchange(Topology(1, ()), (RankGroup(0, (0,)),), 2)
        self.assertEqual(one.rounds, ())
        topology = Topology.preset("complete", 5)
        groups = (RankGroup(4, (4, 0, 2)), RankGroup(1, (1, 3)))
        plan = self.assert_exchange(topology, groups, 1, fallback="error")
        self.assertEqual(_route(plan, 0, 3), (0, 4, 1, 3))
