import unittest

from commscheduler import (
    CapacityGroup,
    Link,
    Request,
    Topology,
    compile_plan,
    relabel_topology,
    replay_plan,
)
from commscheduler.topology_selection import select_topology_ranks

_TOPOLOGY = Topology(
    4,
    (
        Link(0, 2, 2, 3),
        Link(0, 1, 3, 4),
        Link(1, 2, 1, 2),
        Link(2, 3, 1, 5),
        Link(3, 0, 1, 6),
    ),
    (
        CapacityGroup("shared-ingress", 1, ((0, 2), (1, 2))),
        CapacityGroup("removed-port", 2, ((2, 3), (3, 0))),
    ),
)


class TopologySelectionTests(unittest.TestCase):
    def test_retains_only_original_directed_links_and_restricts_shared_groups(self):
        actual = select_topology_ranks(_TOPOLOGY, (2, 0))
        expected = Topology(
            2, (Link(1, 0, 2, 3),), (CapacityGroup("shared-ingress", 1, ((1, 0),)),)
        )
        self.assertEqual(actual, expected)
        plan = compile_plan(actual, Request("broadcast", 2, root=1))
        self.assertEqual(replay_plan(plan, ((), (7, 11))).values, ((7, 11), (7, 11)))
        with self.assertRaisesRegex(ValueError, "cannot reach"):
            compile_plan(actual, Request("broadcast", 1, root=0))

    def test_permutation_of_all_ranks_matches_existing_topology_relabeling(self):
        desired = (3, 1, 0, 2)
        old_mapping = (2, 1, 3, 0)
        self.assertEqual(
            select_topology_ranks(_TOPOLOGY, desired),
            relabel_topology(_TOPOLOGY, old_mapping),
        )

    def test_rejects_empty_duplicate_and_unknown_ranks(self):
        for ranks, pattern in (
            ((), "at least one rank"),
            ((2, 2), "repeats rank 2"),
            ((4,), "outside the topology"),
            ((True,), "selected rank must be an integer"),
        ):
            with self.subTest(ranks=ranks), self.assertRaisesRegex(ValueError, pattern):
                select_topology_ranks(_TOPOLOGY, ranks)
