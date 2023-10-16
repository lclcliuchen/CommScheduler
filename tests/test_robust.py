# Licensed under the MIT License.

import unittest
from itertools import product

from msccl.model import CapacityGroup, Link, Request, Topology
from msccl.planner import compile_plan
from msccl.robust import intersect_topologies, validate_across_variants


def _variants():
    east = Topology(
        4,
        (Link(0, 1, 4, 2), Link(0, 2, 2, 4), Link(1, 2, 5, 3), Link(2, 3)),
        (
            CapacityGroup("wide", 3, ((0, 1), (1, 2), (2, 3))),
            CapacityGroup("retired", 1, ((2, 3),)),
            CapacityGroup("shared", 1, ((0, 1), (2, 3))),
        ),
    )
    west = Topology(
        4,
        (Link(0, 1, 2, 6), Link(0, 2, 2, 9), Link(1, 2, 7), Link(2, 0)),
        (
            CapacityGroup("wide", 5, ((0, 1), (0, 2), (1, 2))),
            CapacityGroup("same", 2, ((0, 1), (1, 2))),
            CapacityGroup("shared", 2, ((0, 2), (1, 2))),
        ),
    )
    return {"east": east, "west": west}


def _fits(topology, load):
    capacities = {(link.source, link.target): link.capacity for link in topology.links}
    return all(
        count <= capacities.get(edge, 0) for edge, count in load.items()
    ) and all(
        sum(load.get(edge, 0) for edge in group.links) <= group.capacity
        for group in topology.capacity_groups
    )


class TopologyIntersectionTest(unittest.TestCase):
    def test_preserves_projected_shared_constraints_and_isolated_rank(self):
        variants = _variants()
        common = intersect_topologies(variants)
        self.assertEqual(common.ranks, 4)
        self.assertEqual(
            common.links, (Link(0, 1, 2, 6), Link(0, 2, 2, 9), Link(1, 2, 5, 3))
        )
        self.assertEqual(
            {group.links: group.capacity for group in common.capacity_groups},
            {
                ((0, 1),): 1,
                ((0, 1), (0, 2), (1, 2)): 5,
                ((0, 1), (1, 2)): 2,
                ((0, 2), (1, 2)): 2,
            },
        )
        self.assertEqual(
            common, intersect_topologies(dict(reversed(tuple(variants.items()))))
        )

    def test_round_feasibility_equals_the_conjunction_of_original_limits(self):
        variants = _variants()
        common = intersect_topologies(variants)
        edges = ((0, 1), (0, 2), (1, 2), (2, 0), (2, 3))
        for counts in product(range(5), range(4), range(8), range(2), range(2)):
            with self.subTest(counts=counts):
                load = dict(zip(edges, counts, strict=True))
                self.assertEqual(
                    _fits(common, load),
                    all(_fits(topology, load) for topology in variants.values()),
                )

    def test_disjoint_variants_produce_a_topology_without_links(self):
        variants = {
            "outbound": Topology(2, (Link(0, 1),)),
            "inbound": Topology(2, (Link(1, 0),)),
        }
        self.assertEqual(intersect_topologies(variants), Topology(2, ()))

    def test_requires_named_topologies_with_one_rank_count(self):
        valid = Topology(1, ())
        for invalid in (
            {},
            [valid],
            {"": valid},
            {" padded": valid},
            {1: valid},
            {"no": {}},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                intersect_topologies(invalid)
        with self.assertRaisesRegex(ValueError, "same number of ranks"):
            intersect_topologies({"one": valid, "two": Topology(2, ())})


class VariantValidationTest(unittest.TestCase):
    def setUp(self):
        self.link = Link(0, 1, 2)
        self.topology = Topology(2, (self.link,))
        self.plan = compile_plan(self.topology, Request("broadcast", 2, root=0))

    def test_checks_rounds_on_original_fabrics_and_retains_group_names(self):
        with_group = Topology(
            2, (self.link,), (CapacityGroup("physical-rail", 2, ((0, 1),)),)
        )
        reports = validate_across_variants(
            self.plan, {"second": self.topology, "first": with_group}
        )
        self.assertEqual(tuple(reports), ("first", "second"))
        self.assertEqual(reports["first"].capacity_group_peaks, (("physical-rail", 2),))
        self.assertEqual(reports["second"].capacity_group_peaks, ())
        self.assertEqual(reports["first"].rounds, reports["second"].rounds)
        self.assertEqual(reports["first"].transfers, 2)
        self.assertIs(self.plan.topology, self.topology)

    def test_identifies_the_original_fabric_and_its_failed_constraint(self):
        weak = Topology(2, (Link(0, 1),))
        shared = Topology(
            2, (self.link,), (CapacityGroup("physical-rail", 1, ((0, 1),)),)
        )
        for bad, reason in (
            (Topology(2, ()), "missing link 0->1"),
            (weak, "capacity of link 0->1"),
            (shared, "capacity of group 'physical-rail'"),
        ):
            with (
                self.subTest(reason=reason),
                self.assertRaisesRegex(ValueError, f"variant 'stressed': .*{reason}"),
            ):
                validate_across_variants(
                    self.plan, {"normal": self.topology, "stressed": bad}
                )

    def test_rejects_mismatched_plan_and_variant_rank_counts(self):
        with self.assertRaisesRegex(
            ValueError, "plan and variants.*same number of ranks"
        ):
            validate_across_variants(self.plan, {"small": Topology(1, ())})


if __name__ == "__main__":
    unittest.main()
