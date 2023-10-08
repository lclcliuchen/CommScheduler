# Licensed under the MIT License.

import unittest
from itertools import product

from msccl.model import CapacityGroup, Link, Topology
from msccl.robust import intersect_topologies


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


if __name__ == "__main__":
    unittest.main()
