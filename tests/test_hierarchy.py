import json
import unittest
from collections import Counter
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from test_runtime_xml import _replay

from commscheduler import (
    CapacityGroup,
    Link,
    Request,
    Slot,
    Topology,
    Transfer,
    compile_plan,
    export_commscheduler_xml,
    replay_plan,
    validate,
)
from commscheduler.__main__ import main
from commscheduler.hierarchy import RankGroup, compile_hierarchical_plan, read_hierarchy
from commscheduler.io import plan_document, read_plan, topology_document


def _crossings(plan, groups):
    group_of = {rank: group.leader for group in groups for rank in group.members}
    return [
        (op.source.rank, op.target.rank)
        for operations in plan.rounds
        for op in operations
        if isinstance(op, Transfer)
        and group_of[op.source.rank] != group_of[op.target.rank]
    ]


class HierarchyTests(unittest.TestCase):
    def test_cli_compiles_saved_groups_and_preserves_output_on_invalid_input(self):
        topology = topology_document(Topology.preset("line", 4))
        example = (
            Path(__file__).resolve().parents[1]
            / "examples"
            / "hierarchy-two-groups.json"
        )
        with TemporaryDirectory() as directory:
            target = Path(directory) / "schedule.json"
            command = ["plan-hierarchical", "allreduce", "--topology", "-"]
            with patch("sys.stdin", StringIO(json.dumps(topology))):
                main([*command, "--hierarchy", str(example), "-o", str(target)])
            saved = target.read_bytes()
            plan = read_plan(json.loads(saved))
            self.assertEqual(
                replay_plan(plan, [[5], [3], [10], [11]]).values, ((29,),) * 4
            )
            with (
                redirect_stderr(StringIO()) as error,
                self.assertRaises(SystemExit) as exit_event,
            ):
                main([*command, "--hierarchy", "-", "-o", str(target)])
            self.assertEqual(exit_event.exception.code, 2)
            self.assertIn("only one input document", error.getvalue())
            self.assertEqual(target.read_bytes(), saved)

    def test_hierarchical_allreduce_halves_cross_group_traffic_on_four_ranks(self):
        groups = read_hierarchy(
            json.loads(
                (
                    Path(__file__).resolve().parents[1]
                    / "examples"
                    / "hierarchy-two-groups.json"
                ).read_text(encoding="utf-8")
            )
        )
        complete = Topology.preset("complete", 4)
        intergroup = tuple(
            (link.source, link.target)
            for link in complete.links
            if link.source // 2 != link.target // 2
        )
        topology = Topology(
            4, complete.links, (CapacityGroup("interconnect", 1, intergroup),)
        )
        request = Request("allreduce", 3)
        plan = compile_hierarchical_plan(topology, request, groups)
        flat = compile_plan(topology, request)
        self.assertEqual(
            (len(_crossings(plan, groups)), len(_crossings(flat, groups))), (6, 12)
        )
        self.assertEqual(set(_crossings(plan, groups)), {(0, 2), (2, 0)})
        self.assertEqual(validate(plan).capacity_group_peaks, (("interconnect", 1),))
        inputs = [[31 * rank + index for index in range(3)] for rank in range(4)]
        self.assertEqual(replay_plan(plan, inputs).values, ((186, 190, 194),) * 4)
        self.assertEqual(
            replay_plan(plan, inputs).values, replay_plan(flat, inputs).values
        )
        self.assertEqual(
            plan, compile_hierarchical_plan(topology, request, reversed(groups))
        )

    def test_hierarchical_reduce_scatter_delivers_only_owner_slots(self):
        topology = Topology.preset("complete", 4, capacity=2)
        groups = (RankGroup(0, (0, 1)), RankGroup(2, (2, 3)))
        plan = compile_hierarchical_plan(topology, Request("reduce-scatter", 2), groups)
        crossings = Counter(_crossings(plan, groups))
        self.assertEqual(crossings, {(0, 2): 4, (2, 0): 4})
        inputs = [[101 * rank + index for index in range(8)] for rank in range(4)]
        self.assertEqual(
            replay_plan(plan, inputs).values,
            ((606, 610), (614, 618), (622, 626), (630, 634)),
        )

    def test_directed_gateway_relays_support_round_trip_schedule_and_runtime_xml(self):
        groups = (RankGroup(0, (0, 1, 2)), RankGroup(3, (3, 4, 5)))
        transit = ((2, 4), (5, 1))
        edges = ((0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), *transit)
        topology = Topology(
            6,
            tuple(Link(*edge) for edge in edges),
            (CapacityGroup("cluster-link", 1, transit),),
        )
        for collective in ("allreduce", "reduce-scatter"):
            with self.subTest(collective=collective):
                request = Request(collective, 2)
                plan = compile_hierarchical_plan(topology, request, groups)
                self.assertEqual(set(_crossings(plan, groups)), set(transit))
                self.assertEqual(
                    validate(plan).capacity_group_peaks, (("cluster-link", 1),)
                )
                self.assertEqual(read_plan(plan_document(plan)), plan)
                inputs = [
                    [37 * rank + index for index in range(request.input_count(6, rank))]
                    for rank in range(6)
                ]
                xml_values, origins = _replay(
                    export_commscheduler_xml(plan, channels=2), inputs
                )
                indices = [
                    [
                        output if collective == "allreduce" else rank * 2 + output
                        for output in range(2)
                    ]
                    for rank in range(6)
                ]
                expected = tuple(
                    tuple(sum(row[index] for row in inputs) for index in rank)
                    for rank in indices
                )
                self.assertEqual(xml_values, expected)
                self.assertEqual(replay_plan(plan, inputs).values, expected)
                self.assertEqual(
                    origins,
                    tuple(
                        tuple(
                            Counter(Slot(source, index) for source in range(6))
                            for index in row
                        )
                        for row in indices
                    ),
                )

    def test_singleton_groups_and_single_rank(self):
        for ranks in (1, 3):
            topology = Topology.preset("line", ranks)
            groups = tuple(RankGroup(rank, (rank,)) for rank in range(ranks))
            for kind in ("allreduce", "reduce-scatter"):
                with self.subTest(ranks=ranks, kind=kind):
                    request = Request(kind, 2)
                    inputs = [
                        [
                            rank + index
                            for index in range(request.input_count(ranks, rank))
                        ]
                        for rank in range(ranks)
                    ]
                    plan = compile_hierarchical_plan(topology, request, groups)
                    self.assertEqual(
                        replay_plan(plan, inputs).values,
                        replay_plan(compile_plan(topology, request), inputs).values,
                    )
                    self.assertEqual(len(plan.rounds) == 0, ranks == 1)

    def test_three_nonconsecutive_groups_share_directed_gateway_ring(self):
        groups = (
            RankGroup(4, (4, 0)),
            RankGroup(1, (3, 1)),
            RankGroup(5, (5, 2)),
        )
        intergroup = ((0, 3), (1, 2), (5, 4))
        local = ((4, 0), (0, 4), (1, 3), (3, 1), (5, 2), (2, 5))
        topology = Topology(
            6,
            tuple(Link(*edge) for edge in local + intergroup),
            (
                CapacityGroup("uplink", 1, intergroup[:2]),
                CapacityGroup("transit", 2, intergroup),
            ),
        )
        request = Request("allreduce", 3)
        plan = compile_hierarchical_plan(topology, request, groups)
        self.assertEqual(set(_crossings(plan, groups)), set(intergroup))
        self.assertEqual(
            validate(plan).capacity_group_peaks, (("transit", 2), ("uplink", 1))
        )
        self.assertEqual(
            replay_plan(plan, [[rank, rank + 1, rank + 2] for rank in range(6)]).values,
            ((15, 21, 27),) * 6,
        )

    def test_rejects_modes_and_invalid_hierarchy_documents(self):
        with self.assertRaisesRegex(ValueError, "expected hierarchy format"):
            read_hierarchy({"format": "v1", "groups": []})
        with self.assertRaisesRegex(ValueError, "invalid rank group fields"):
            read_hierarchy({"format": "commscheduler.hierarchy/v2", "groups": [{"ranks": []}]})
        with self.assertRaisesRegex(ValueError, "rank group members must be an array"):
            read_hierarchy(
                {
                    "format": "commscheduler.hierarchy/v2",
                    "groups": [{"leader": 0, "members": "0"}],
                }
            )
        with self.assertRaisesRegex(ValueError, "at least one member"):
            RankGroup(0, ())
        with self.assertRaisesRegex(ValueError, "must belong"):
            RankGroup(0, (1,))
        with self.assertRaisesRegex(ValueError, "repeats a member"):
            RankGroup(0, (0, 0))
        with self.assertRaisesRegex(ValueError, "group member rank must be an integer"):
            RankGroup(0, (0, True))
        with self.assertRaisesRegex(
            ValueError, "supports allreduce, alltoall and reduce-scatter"
        ):
            compile_hierarchical_plan(
                Topology.preset("line", 2),
                Request("broadcast", 1, 0),
                (RankGroup(0, (0, 1)),),
            )

    def test_rejects_gaps_overlaps_and_out_of_bounds_ranks(self):
        topology = Topology.preset("line", 3)
        request = Request("allreduce", 1)
        for groups, error in (
            ((), "do not cover ranks"),
            ((RankGroup(0, (0, 1)),), "do not cover ranks"),
            (
                (RankGroup(0, (0, 1)), RankGroup(2, (1, 2))),
                "rank 1 belongs to more than one group",
            ),
            ((RankGroup(0, (0, 1, 2, 3)),), "rank 3 is outside the topology"),
            (([0, 1, 2],), "must contain RankGroup records"),
        ):
            with self.subTest(groups=groups), self.assertRaisesRegex(ValueError, error):
                compile_hierarchical_plan(topology, request, groups)

    def test_rejects_unreachable_leaders_and_forbidden_intragroup_detours(self):
        groups = (RankGroup(0, (0, 1)), RankGroup(2, (2, 3)))
        local = (Link(0, 1), Link(1, 0), Link(2, 3), Link(3, 2))
        with self.assertRaisesRegex(
            ValueError, "intergroup leader 0 cannot receive from leaders"
        ):
            compile_hierarchical_plan(
                Topology(4, (*local, Link(1, 2))), Request("reduce-scatter", 1), groups
            )
        with self.assertRaisesRegex(
            ValueError, "intergroup leader 0 cannot reach leaders"
        ):
            compile_hierarchical_plan(
                Topology(4, (*local, Link(2, 1))), Request("allreduce", 1), groups
            )
        with self.assertRaisesRegex(
            ValueError, "cannot receive from members .* within its group"
        ):
            compile_hierarchical_plan(
                Topology(
                    4, (Link(0, 1), Link(1, 2), Link(2, 0), Link(2, 3), Link(3, 2))
                ),
                Request("allreduce", 1),
                groups,
            )
        with self.assertRaisesRegex(
            ValueError, "cannot reach members .* within its group"
        ):
            compile_hierarchical_plan(
                Topology(
                    4, (Link(1, 0), Link(0, 2), Link(2, 1), Link(2, 3), Link(3, 2))
                ),
                Request("allreduce", 1),
                groups,
            )
