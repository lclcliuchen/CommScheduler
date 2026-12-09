import unittest

from commscheduler import (
    CapacityGroup,
    Link,
    RankGroup,
    Slot,
    Topology,
    compile_distributed_alltoall,
    export_commscheduler_xml,
    read_commscheduler_xml,
    verify_runtime_replay,
)
from commscheduler.fabric_topology import (
    FabricCapacityGroup,
    FabricHost,
    FabricLink,
    RankLocation,
    compose_fabric,
    replicate_fabric,
)


def _heterogeneous_fabric():
    first = FabricHost(
        "rack/a",
        Topology(
            2, (Link(0, 1, 2), Link(1, 0, 3)), (CapacityGroup("local", 1, ((1, 0),)),)
        ),
        ("GPU2", "GPU0"),
        "GPU0",
    )
    second = FabricHost(
        "rack-b",
        Topology(
            3,
            Topology.preset("complete", 3).links,
            (CapacityGroup("local", 2, ((0, 1), (1, 2))),),
        ),
        ("GPU7", "GPU4", "GPU1"),
        "GPU7",
    )
    source, egress = RankLocation("rack/a", "GPU2"), RankLocation("rack/a", "GPU0")
    ingress, other = RankLocation("rack-b", "GPU7"), RankLocation("rack-b", "GPU1")
    links = (FabricLink(egress, ingress, 2, 5), FabricLink(other, source, 1, 8))
    limits = (
        FabricCapacityGroup("left-uplink", 1, ((source, egress), (egress, ingress))),
    )
    return (first, second), links, limits


class FabricCompositionTests(unittest.TestCase):
    def test_preserves_device_order_and_asymmetric_edges_across_hosts(self):
        composed = compose_fabric(*_heterogeneous_fabric())
        self.assertEqual(
            composed.locations,
            (
                RankLocation("rack/a", "GPU2"),
                RankLocation("rack/a", "GPU0"),
                RankLocation("rack-b", "GPU7"),
                RankLocation("rack-b", "GPU4"),
                RankLocation("rack-b", "GPU1"),
            ),
        )
        self.assertEqual(
            composed.groups, (RankGroup(1, (0, 1)), RankGroup(2, (2, 3, 4)))
        )
        self.assertEqual(composed.topology.ranks, 5)
        self.assertIn(Link(1, 2, 2, 5), composed.topology.links)
        self.assertIn(Link(4, 0, 1, 8), composed.topology.links)
        self.assertFalse(
            any(
                (link.source, link.target) == (2, 1) for link in composed.topology.links
            )
        )
        self.assertEqual(
            set(composed.topology.capacity_groups),
            {
                CapacityGroup("rack%2Fa/local", 1, ((1, 0),)),
                CapacityGroup("rack-b/local", 2, ((2, 3), (3, 4))),
                CapacityGroup("left-uplink", 1, ((0, 1), (1, 2))),
            },
        )

    def test_composed_topology_feeds_the_distributed_planner_and_xml_reader(self):
        fabric = compose_fabric(*_heterogeneous_fabric())
        routed = compile_distributed_alltoall(fabric.topology, fabric.groups)
        inputs = [
            [rank * 10 + destination for destination in range(5)] for rank in range(5)
        ]
        program = read_commscheduler_xml(export_commscheduler_xml(routed.plan, channels=2))
        result = verify_runtime_replay(routed.plan, program, inputs, dtype="int32")
        self.assertEqual(
            result.runtime.values,
            tuple(tuple(row[rank] for row in inputs) for rank in range(5)),
        )
        self.assertEqual(
            result.runtime.origins,
            tuple(
                tuple((Slot(source, target),) for source in range(5))
                for target in range(5)
            ),
        )
        self.assertEqual(
            dict(result.reference.stats.capacity_group_peaks)["left-uplink"], 1
        )

    def test_uses_the_explicit_fabric_and_rejects_unresolved_edges(self):
        hosts, links, groups = _heterogeneous_fabric()
        missing = FabricLink(RankLocation("rack/a", "GPU9"), links[0].target)
        with self.assertRaisesRegex(
            ValueError, "unknown device 'GPU9' on host 'rack/a'"
        ):
            compose_fabric(hosts, (*links, missing), groups)
        absent_edge = FabricCapacityGroup(
            "none", 1, ((links[0].target, links[0].source),)
        )
        with self.assertRaisesRegex(ValueError, "references missing link 2->1"):
            compose_fabric(hosts, links, (*groups, absent_edge))
        with self.assertRaisesRegex(ValueError, "duplicate fabric host"):
            compose_fabric((hosts[0], hosts[0]))

    def test_rejects_wrong_device_shape_and_fabric_self_links(self):
        topology = Topology.preset("line", 2)
        with self.assertRaisesRegex(ValueError, "one device label per local rank"):
            FabricHost("host", topology, ("GPU0",), "GPU0")
        with self.assertRaisesRegex(ValueError, "repeats a device"):
            FabricHost("host", topology, ("GPU0", "GPU0"), "GPU0")
        with self.assertRaisesRegex(ValueError, "leader must name a local device"):
            FabricHost("host", topology, ("GPU0", "GPU1"), "GPU9")
        with self.assertRaisesRegex(ValueError, "connect different hosts"):
            FabricLink(RankLocation("a", "GPU0"), RankLocation("a", "GPU1"))


class ReplicatedFabricTests(unittest.TestCase):
    def test_binds_host_local_links_and_caps_each_shared_port(self):
        local = Topology(
            2,
            (Link(0, 1, 2, 3), Link(1, 0, 3, 2)),
            (CapacityGroup("local-switch", 1, ((0, 1), (1, 0))),),
        )
        fabric = replicate_fabric(
            local,
            ("second", "first"),
            remote_capacity=3,
            remote_cost=7,
            ingress_capacity=2,
            egress_capacity=1,
            leader=1,
            devices=("GPU2", "GPU0"),
        )
        self.assertEqual(fabric.groups, (RankGroup(1, (0, 1)), RankGroup(3, (2, 3))))
        self.assertEqual(fabric.locations[2], RankLocation("first", "GPU2"))
        edges = {
            (link.source, link.target): (link.capacity, link.cost)
            for link in fabric.topology.links
        }
        self.assertEqual(len(edges), 12)
        for source in range(4):
            for target in range(4):
                if source != target and source // 2 != target // 2:
                    self.assertEqual(edges[source, target], (3, 7))
        self.assertEqual(edges[0, 1], (2, 3))
        self.assertEqual(edges[3, 2], (3, 2))
        groups = {group.name: group for group in fabric.topology.capacity_groups}
        self.assertEqual(
            groups["first/local-switch"],
            CapacityGroup("first/local-switch", 1, ((2, 3), (3, 2))),
        )
        self.assertEqual(
            groups["fabric-ingress:first"].links, ((0, 2), (0, 3), (1, 2), (1, 3))
        )
        self.assertEqual(
            groups["fabric-egress:first"].links, ((2, 0), (2, 1), (3, 0), (3, 1))
        )
        self.assertEqual(groups["fabric-ingress:first"].capacity, 2)
        self.assertEqual(groups["fabric-egress:first"].capacity, 1)

    def test_single_host_keeps_local_graph_and_budget_counts_replication(self):
        source = Topology.preset("line", 2)
        fabric = replicate_fabric(
            source, ("only",), ingress_capacity=1, egress_capacity=1
        )
        self.assertEqual(fabric.topology, source)
        with self.assertRaisesRegex(ValueError, "replication exceeds its work budget"):
            replicate_fabric(source, ("a", "b"), max_work_items=1)
        with self.assertRaisesRegex(ValueError, "repeats a host name"):
            replicate_fabric(source, ("a", "a"))
