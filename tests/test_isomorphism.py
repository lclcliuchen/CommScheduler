import json
import unittest
from collections import Counter
from dataclasses import replace
from importlib.util import find_spec
from itertools import permutations
from pathlib import Path
from random import Random

from commscheduler import (
    CapacityGroup,
    CustomRequest,
    Link,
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
from commscheduler.io import read_topology
from commscheduler.isomorphism import (
    TopologyMatch,
    find_topology_isomorphism,
    relabel_topology,
    transplant_plan,
)

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
_PERMUTATION = (2, 0, 3, 1)


def _fixture(name):
    return read_topology(
        json.loads((_EXAMPLES / f"isomorphism-{name}-topology.json").read_text())
    )


def _oracle_signature(topology, permutation):
    links = {
        (permutation[link.source], permutation[link.target], link.capacity, link.cost)
        for link in topology.links
    }
    pools = Counter(
        (
            group.capacity,
            frozenset(
                (permutation[source], permutation[target])
                for source, target in group.links
            ),
        )
        for group in topology.capacity_groups
    )
    return links, pools


def _move_rows(rows, mapping, *, peer_chunks=None):
    old_ranks_in_new_order = sorted(range(len(mapping)), key=mapping.__getitem__)
    result = []
    for original in old_ranks_in_new_order:
        row = rows[original]
        if peer_chunks is not None:
            row = [
                value
                for owner in old_ranks_in_new_order
                for value in row[owner * peer_chunks : (owner + 1) * peer_chunks]
            ]
        result.append(tuple(row))
    return tuple(result)


class IsomorphismTests(unittest.TestCase):
    def test_weighted_directed_links_and_overlapping_groups_allow_rank_and_label_changes(
        self,
    ):
        source, target = _fixture("source"), _fixture("target")
        expected_target = relabel_topology(source, _PERMUTATION)
        self.assertEqual(expected_target.links, target.links)
        self.assertNotEqual(expected_target.capacity_groups, target.capacity_groups)
        known = _oracle_signature(source, _PERMUTATION)
        self.assertEqual(known, _oracle_signature(target, range(target.ranks)))

        found = find_topology_isomorphism(source, target)
        self.assertEqual((found.status, found.mapping), ("matched", _PERMUTATION))
        self.assertEqual(find_topology_isomorphism(source, target), found)
        self.assertEqual(
            find_topology_isomorphism(source, source),
            TopologyMatch("matched", tuple(range(4)), 0),
        )
        self.assertEqual(
            find_topology_isomorphism(source, target, max_states=1),
            TopologyMatch("incomplete", None, 1),
        )

    def test_same_edge_group_tags_do_not_prove_same_group_membership(self):
        ring = Topology.preset("ring", 4, capacity=2)
        first, second, third, fourth = tuple(
            (link.source, link.target) for link in ring.links
        )
        adjacent = Topology(
            4,
            ring.links,
            (
                CapacityGroup("a", 1, (first, second)),
                CapacityGroup("b", 1, (third, fourth)),
            ),
        )
        opposite = Topology(
            4,
            ring.links,
            (
                CapacityGroup("x", 1, (first, third)),
                CapacityGroup("y", 1, (second, fourth)),
            ),
        )
        result = find_topology_isomorphism(adjacent, opposite)
        self.assertEqual((result.status, result.mapping), ("different", None))
        self.assertGreater(result.states_examined, 0)
        duplicated = replace(
            adjacent,
            capacity_groups=(
                *adjacent.capacity_groups,
                CapacityGroup("aa", 1, (first, second)),
            ),
        )
        self.assertEqual(
            find_topology_isomorphism(adjacent, duplicated).status, "different"
        )
        self.assertEqual(
            find_topology_isomorphism(ring, Topology.preset("ring", 3)).status,
            "different",
        )

    def test_search_matches_exhaustive_oracle_for_asymmetric_group_fixtures(self):
        random = Random(128)
        cases = []
        for index in range(18):
            ranks = 4 + index % 2
            edges = [(rank, (rank + 1) % ranks) for rank in range(ranks)]
            eligible = [
                (src, dst)
                for src in range(ranks)
                for dst in range(ranks)
                if src != dst and (src, dst) not in edges
            ]
            edges.extend(random.sample(eligible, k=3))
            links = tuple(
                Link(src, dst, random.randrange(1, 4), random.randrange(1, 4))
                for src, dst in edges
            )
            source = Topology(
                ranks,
                links,
                (
                    CapacityGroup("one", 2, tuple(random.sample(edges, 3))),
                    CapacityGroup("two", 1, tuple(random.sample(edges, 4))),
                ),
            )
            mapping = tuple(random.sample(range(ranks), ranks))
            target = relabel_topology(source, mapping)
            if index % 2:
                groups = list(target.capacity_groups)
                replaced_edges = random.sample(
                    [(link.source, link.target) for link in target.links], 3
                )
                groups[0] = replace(groups[0], links=replaced_edges)
                target = replace(target, capacity_groups=groups)
            cases.append((source, target))

        matched = set()
        for source, target in cases:
            expected = _oracle_signature(target, range(target.ranks))
            solutions = {
                mapping
                for mapping in permutations(range(source.ranks))
                if _oracle_signature(source, mapping) == expected
            }
            actual = find_topology_isomorphism(source, target)
            self.assertEqual(actual.status, "matched" if solutions else "different")
            if solutions:
                self.assertIn(actual.mapping, solutions)
            matched.add(actual.status)
        self.assertEqual(matched, {"matched", "different"})

    def test_all_stock_collectives_remap_peer_segments_roots_and_outputs(self):
        source, target = _fixture("source"), _fixture("target")
        mapping = _PERMUTATION
        for kind in (
            "allgather",
            "allreduce",
            "alltoall",
            "broadcast",
            "reduce-scatter",
        ):
            with self.subTest(collective=kind):
                request = Request(kind, 2, 1 if kind == "broadcast" else None)
                plan = compile_plan(source, request)
                relocated = transplant_plan(plan, target, mapping)
                inputs = [
                    [
                        100 * rank + index
                        for index in range(request.input_count(4, rank))
                    ]
                    for rank in range(4)
                ]
                moved_inputs = _move_rows(
                    inputs,
                    mapping,
                    peer_chunks=2 if kind in {"alltoall", "reduce-scatter"} else None,
                )
                expected = _move_rows(
                    replay_plan(plan, inputs).values,
                    mapping,
                    peer_chunks=2 if kind in {"allgather", "alltoall"} else None,
                )
                self.assertEqual(replay_plan(relocated, moved_inputs).values, expected)
                self.assertEqual(validate(relocated).rounds, validate(plan).rounds)
                self.assertEqual(
                    validate(relocated).transfers, validate(plan).transfers
                )
                self.assertIs(relocated.topology, target)
                if kind == "broadcast":
                    self.assertEqual(relocated.request.root, mapping[request.root])
                if kind == "alltoall":
                    result = replay_runtime_program(
                        read_commscheduler_xml(export_commscheduler_xml(relocated)), moved_inputs
                    )
                    self.assertEqual(result.values, expected)

    def test_custom_rank_extents_and_original_input_origins_are_preserved(self):
        source, target = _fixture("source"), _fixture("target")
        mapping = _PERMUTATION
        request = CustomRequest(
            (2, 0, 1, 1),
            (
                ((Slot(2, 0), Slot(0, 1)),),
                ((Slot(3, 0),), (Slot(0, 0),)),
                (),
                ((Slot(0, 1),),),
            ),
        )
        plan = compile_plan(source, request)
        relocated = transplant_plan(plan, target, mapping)
        self.assertEqual(relocated.request.input_counts, (0, 1, 2, 1))
        self.assertEqual(
            relocated.request.output_sources,
            (
                ((Slot(1, 0),), (Slot(2, 0),)),
                ((Slot(2, 1),),),
                ((Slot(2, 1), Slot(3, 0)),),
                (),
            ),
        )
        inputs = [[5, 7], [], [11], [13]]
        self.assertEqual(
            replay_plan(relocated, _move_rows(inputs, mapping)).values,
            ((13, 5), (7,), (18,), ()),
        )

    @unittest.skipUnless(
        find_spec("z3") is not None, "exact solver extra is unavailable"
    )
    def test_exact_schedule_can_be_reversed_without_replanning(self):
        source = Topology.preset("ring", 3)
        mapping = (2, 1, 0)
        target = relabel_topology(source, mapping)
        original = compile_plan(source, Request("allreduce", 1), routing="exact")
        transplanted = transplant_plan(original, target, mapping)
        self.assertEqual(validate(transplanted).rounds, validate(original).rounds)
        self.assertEqual(
            replay_plan(transplanted, [[11], [7], [5]]).values, ((23,),) * 3
        )
        self.assertEqual(transplant_plan(transplanted, source, mapping), original)

    def test_rejects_invalid_or_incompatible_mappings_and_malformed_input(self):
        source, target = _fixture("source"), _fixture("target")
        with self.assertRaisesRegex(ValueError, "state budget"):
            find_topology_isomorphism(source, target, max_states=True)
        with self.assertRaisesRegex(ValueError, "two Topology"):
            find_topology_isomorphism(source, "target")
        with self.assertRaisesRegex(ValueError, "requires a Topology"):
            relabel_topology(None, _PERMUTATION)
        for invalid in ((0, 1, 2), (0, 1, 2, 2), (False, 1, 2, 3)):
            with (
                self.subTest(mapping=invalid),
                self.assertRaisesRegex(ValueError, "permutation"),
            ):
                relabel_topology(source, invalid)

        plan = compile_plan(source, Request("allgather", 1))
        with self.assertRaisesRegex(ValueError, "a Plan and a target Topology"):
            transplant_plan("plan", target, _PERMUTATION)
        with self.assertRaisesRegex(ValueError, "does not preserve"):
            transplant_plan(plan, target, (0, 1, 2, 3))
        modified = replace(
            target, links=(replace(target.links[0], cost=90), *target.links[1:])
        )
        self.assertEqual(
            find_topology_isomorphism(source, modified).status, "different"
        )
        with self.assertRaisesRegex(ValueError, "does not preserve"):
            transplant_plan(plan, modified, _PERMUTATION)
        missing = replace(target, capacity_groups=target.capacity_groups[:1])
        with self.assertRaisesRegex(ValueError, "does not preserve"):
            transplant_plan(plan, missing, _PERMUTATION)
        wrong = replace(
            plan, outputs=(tuple(reversed(plan.outputs[0])), *plan.outputs[1:])
        )
        with self.assertRaisesRegex(ValueError, "incorrect collective provenance"):
            transplant_plan(wrong, target, _PERMUTATION)
