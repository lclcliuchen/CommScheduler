import json
import unittest
from copy import deepcopy

from test_fabric_topology import _heterogeneous_fabric

from msccl.fabric_io import (
    FABRIC_LAYOUT_FORMAT,
    composed_fabric_document,
    read_composed_fabric,
    read_fabric_layout,
)
from msccl.fabric_topology import compose_fabric
from msccl.hierarchy import read_hierarchy
from msccl.io import read_topology, topology_document


def named_layout_document():
    hosts, links, limits = _heterogeneous_fabric()
    return {
        "format": FABRIC_LAYOUT_FORMAT,
        "hosts": [
            {
                "name": host.name,
                "devices": list(host.devices),
                "leader": host.leader,
                "topology": topology_document(host.topology),
            }
            for host in hosts
        ],
        "links": [
            {
                "source": [link.source.host, link.source.device],
                "target": [link.target.host, link.target.device],
                "capacity": link.capacity,
                "cost": link.cost,
            }
            for link in links
        ],
        "capacity_groups": [
            {
                "name": group.name,
                "capacity": group.capacity,
                "links": [
                    [[source.host, source.device], [target.host, target.device]]
                    for source, target in group.links
                ],
            }
            for group in limits
        ],
    }


class FabricDocumentsTests(unittest.TestCase):
    def test_resolved_bundle_round_trip_retains_ordinary_planner_inputs(self):
        expected = compose_fabric(*_heterogeneous_fabric())
        fabric = read_fabric_layout(named_layout_document())
        self.assertEqual(fabric, expected)
        encoded = json.loads(json.dumps(composed_fabric_document(fabric)))
        self.assertEqual(read_composed_fabric(encoded), fabric)
        self.assertEqual(read_topology(encoded["topology"]), fabric.topology)
        self.assertEqual(read_hierarchy(encoded["hierarchy"]), fabric.groups)
        self.assertEqual(
            encoded["ranks"][1], {"rank": 1, "host": "rack/a", "device": "GPU0"}
        )

    def test_rank_map_and_host_partition_must_agree(self):
        original = composed_fabric_document(read_fabric_layout(named_layout_document()))
        for change, pattern in (
            (lambda value: value["ranks"][0].update(rank=1), "consecutive ranks"),
            (lambda value: value["ranks"][0].update(device="GPU0"), "unique location"),
            (lambda value: value["ranks"][0].update(host="rack-b"), "same host groups"),
            (lambda value: value["ranks"].pop(), "unique location"),
            (
                lambda value: value["hierarchy"]["groups"][1]["members"].pop(),
                "do not cover ranks",
            ),
        ):
            mutated = deepcopy(original)
            change(mutated)
            with (
                self.subTest(pattern=pattern),
                self.assertRaisesRegex(ValueError, pattern),
            ):
                read_composed_fabric(mutated)

    def test_rejects_schema_and_endpoint_errors_before_binding(self):
        original = named_layout_document()
        for change, pattern in (
            (
                lambda value: value.update(format="legacy"),
                "expected fabric layout format",
            ),
            (
                lambda value: value["links"][0].update(source=["rack/a"]),
                "host and device label",
            ),
            (
                lambda value: value["capacity_groups"][0].update(
                    links=[[["rack/a", "GPU2"]]]
                ),
                "two locations",
            ),
            (
                lambda value: value["links"][0].update(bidirectional=True),
                "unknown.*bidirectional",
            ),
        ):
            mutated = deepcopy(original)
            change(mutated)
            with (
                self.subTest(pattern=pattern),
                self.assertRaisesRegex(ValueError, pattern),
            ):
                read_fabric_layout(mutated)
