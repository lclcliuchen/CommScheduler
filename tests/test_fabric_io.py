import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from test_cli import command
from test_fabric_topology import _heterogeneous_fabric

from commscheduler.fabric_io import (
    FABRIC_LAYOUT_FORMAT,
    composed_fabric_document,
    read_composed_fabric,
    read_fabric_layout,
)
from commscheduler.fabric_topology import compose_fabric, replicate_fabric
from commscheduler.hierarchy import read_hierarchy
from commscheduler.io import read_topology, topology_document
from commscheduler.model import Topology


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

    def test_cli_exports_the_fabric_and_compatible_planner_inputs(self):
        layout = json.dumps(named_layout_document())
        bundle = command("compose-fabric", "-", stdin=layout)
        self.assertEqual(bundle.returncode, 0, bundle.stderr)
        expected = read_composed_fabric(json.loads(bundle.stdout))
        self.assertEqual(expected, read_fabric_layout(named_layout_document()))
        rank_map = command("compose-fabric", "-", "--format", "ranks", stdin=layout)
        self.assertEqual(rank_map.returncode, 0, rank_map.stderr)
        self.assertEqual(
            json.loads(rank_map.stdout), json.loads(bundle.stdout)["ranks"]
        )
        with TemporaryDirectory() as directory:
            paths = {
                kind: Path(directory) / f"{kind}.json"
                for kind in ("topology", "hierarchy")
            }
            for kind, path in paths.items():
                saved = command(
                    "compose-fabric", "-", "--format", kind, "-o", path, stdin=layout
                )
                self.assertEqual(saved.returncode, 0, saved.stderr)
            plan = command(
                "plan-distributed-alltoall",
                "--topology",
                paths["topology"],
                "--hierarchy",
                paths["hierarchy"],
            )
            self.assertEqual(plan.returncode, 0, plan.stderr)
            planned = json.loads(plan.stdout)
            self.assertEqual(planned["topology"], json.loads(bundle.stdout)["topology"])
            self.assertEqual(len(planned["outputs"]), 5)
            from_bundle = command(
                "plan-distributed-alltoall", "--fabric", "-", stdin=bundle.stdout
            )
            self.assertEqual(from_bundle.returncode, 0, from_bundle.stderr)
            self.assertEqual(json.loads(from_bundle.stdout), planned)

    def test_distributed_planning_checks_fabric_and_separate_input_combinations(self):
        for flags, pattern in (
            (("--topology", "graph.json"), "--topology requires --hierarchy"),
            (
                ("--fabric", "fabric.json", "--hierarchy", "hierarchy.json"),
                "--hierarchy requires --topology",
            ),
            (("--fabric", "-", "--local-template", "-"), "only one input document"),
        ):
            with self.subTest(flags=flags):
                result = command("plan-distributed-alltoall", *flags, stdin="{}")
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(pattern, result.stderr)

        fabric = read_fabric_layout(named_layout_document())
        invalid = composed_fabric_document(fabric)
        invalid["ranks"][2]["host"] = invalid["ranks"][0]["host"]
        result = command(
            "plan-distributed-alltoall", "--fabric", "-", stdin=json.dumps(invalid)
        )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("same host groups", result.stderr)

    def test_cli_rejects_unknown_devices_before_replacing_saved_output(self):
        document = named_layout_document()
        document["links"][0]["source"] = ["rack/a", "GPU5"]
        with TemporaryDirectory() as directory:
            output = Path(directory) / "existing.json"
            output.write_text("original", encoding="utf-8")
            result = command(
                "compose-fabric", "-", "-o", output, stdin=json.dumps(document)
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("unknown device 'GPU5' on host 'rack/a'", result.stderr)
            self.assertEqual(output.read_text(encoding="utf-8"), "original")

    def test_cli_replication_applies_shared_ports_and_device_order(self):
        source = Topology.preset("line", 2, capacity=2)
        layout = json.dumps(topology_document(source))
        flags = (
            "replicate-fabric",
            "-",
            "--hosts",
            "green",
            "blue",
            "--devices",
            "GPU2",
            "GPU0",
            "--remote-capacity",
            2,
            "--remote-cost",
            3,
            "--ingress-capacity",
            2,
            "--egress-capacity",
            1,
            "--leader",
            1,
        )
        result = command(*flags, stdin=layout)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            read_composed_fabric(json.loads(result.stdout)),
            replicate_fabric(
                source,
                ("green", "blue"),
                remote_capacity=2,
                remote_cost=3,
                ingress_capacity=2,
                egress_capacity=1,
                leader=1,
                devices=("GPU2", "GPU0"),
            ),
        )
        tight = command(*flags, "--max-work-items", 2, stdin=layout)
        self.assertEqual(tight.returncode, 2)
        self.assertIn("replication exceeds its work budget", tight.stderr)
