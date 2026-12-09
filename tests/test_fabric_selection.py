import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from test_cli import command

from commscheduler import (
    CapacityGroup,
    Link,
    RankGroup,
    RankLocation,
    compile_distributed_alltoall,
    composed_fabric_document,
    load_fabric_layout,
    read_composed_fabric,
    replay_plan,
    select_fabric_devices,
)

_FIXTURE = Path(__file__).resolve().parents[1] / "examples/fabric-two-hosts/layout.json"
_LEFT_SOURCE = RankLocation("left-host", "GPU2")
_LEFT_LEADER = RankLocation("left-host", "GPU0")
_RIGHT_LEADER = RankLocation("right-host", "GPU7")
_RIGHT_OTHER = RankLocation("right-host", "GPU4")
_RIGHT_SOURCE = RankLocation("right-host", "GPU1")


class FabricSelectionTests(unittest.TestCase):
    def setUp(self):
        self.fabric = load_fabric_layout(_FIXTURE)

    def test_interleaved_device_order_retains_physical_link_caps_and_host_groups(self):
        devices = (_RIGHT_SOURCE, _LEFT_LEADER, _RIGHT_LEADER, _LEFT_SOURCE)
        selected = select_fabric_devices(self.fabric, devices)
        self.assertEqual(selected.locations, devices)
        self.assertEqual(selected.groups, (RankGroup(2, (0, 2)), RankGroup(1, (1, 3))))
        self.assertIn(Link(1, 2, 2, 5), selected.topology.links)
        self.assertIn(Link(0, 3, 1, 8), selected.topology.links)
        self.assertEqual(
            selected.topology.capacity_groups,
            (
                CapacityGroup("left-uplink", 1, ((1, 2), (3, 1))),
                CapacityGroup("shared-fabric", 1, ((0, 3), (1, 2))),
            ),
        )
        self.assertEqual(
            read_composed_fabric(composed_fabric_document(selected)), selected
        )
        plan = compile_distributed_alltoall(selected.topology, selected.groups).plan
        inputs = tuple(
            tuple(100 * rank + peer for peer in range(4)) for rank in range(4)
        )
        self.assertEqual(
            replay_plan(plan, inputs).values,
            tuple(tuple(100 * rank + peer for rank in range(4)) for peer in range(4)),
        )

    def test_omitted_leader_needs_selected_replacement(self):
        with self.assertRaisesRegex(
            ValueError, "replacement for excluded leader 'GPU0'"
        ):
            select_fabric_devices(self.fabric, (_LEFT_SOURCE,))
        selected = select_fabric_devices(
            self.fabric, (_LEFT_SOURCE,), leaders=(_LEFT_SOURCE,)
        )
        self.assertEqual(selected.groups, (RankGroup(0, (0,)),))
        self.assertEqual(selected.topology.links, ())
        self.assertEqual(selected.topology.capacity_groups, ())

    def test_losing_gateway_keeps_partial_limits_and_directed_disconnect(self):
        selected = select_fabric_devices(
            self.fabric,
            (_LEFT_SOURCE, _LEFT_LEADER, _RIGHT_OTHER, _RIGHT_SOURCE),
            leaders=(_RIGHT_SOURCE,),
        )
        self.assertEqual(
            selected.topology.capacity_groups,
            (
                CapacityGroup("left-uplink", 1, ((0, 1),)),
                CapacityGroup("shared-fabric", 1, ((3, 0),)),
            ),
        )
        with self.assertRaisesRegex(ValueError, "no direct host route for ranks 0->2"):
            compile_distributed_alltoall(selected.topology, selected.groups)

    def test_validate_duplicate_unknown_and_empty_selection_and_leaders(self):
        chosen = (_LEFT_SOURCE, _LEFT_LEADER)
        for devices, leaders, exception, pattern in (
            ((), (), ValueError, "at least one rank"),
            ((_LEFT_SOURCE, _LEFT_SOURCE), (), ValueError, "repeats device"),
            (
                (RankLocation("left-host", "GPU3"),),
                (),
                ValueError,
                "unknown on 'left-host'",
            ),
            (("GPU2",), (), TypeError, "must be RankLocation"),
            (chosen, ("GPU2",), TypeError, "must be RankLocation"),
            (chosen, (_RIGHT_LEADER,), ValueError, "must be selected"),
            (chosen, chosen, ValueError, "multiple leaders"),
        ):
            with (
                self.subTest(devices=devices, leaders=leaders),
                self.assertRaisesRegex(exception, pattern),
            ):
                select_fabric_devices(self.fabric, devices, leaders=leaders)

    def test_cli_extracts_a_host_rank_map_and_checks_leader_before_writing(self):
        encoded = json.dumps(composed_fabric_document(self.fabric))
        selected = command(
            "select-fabric",
            "-",
            "--device",
            "right-host",
            "GPU1",
            "--device",
            "left-host",
            "GPU2",
            "--leader",
            "right-host",
            "GPU1",
            "--leader",
            "left-host",
            "GPU2",
            "--format",
            "ranks",
            stdin=encoded,
        )
        self.assertEqual(selected.returncode, 0, selected.stderr)
        self.assertEqual(
            json.loads(selected.stdout),
            [
                {"rank": 0, "host": "right-host", "device": "GPU1"},
                {"rank": 1, "host": "left-host", "device": "GPU2"},
            ],
        )
        with TemporaryDirectory() as directory:
            output = Path(directory) / "bundle.json"
            output.write_text(encoded, encoding="utf-8")
            rejected = command(
                "select-fabric",
                "-",
                "--device",
                "right-host",
                "GPU4",
                "-o",
                output,
                stdin=encoded,
            )
            self.assertEqual(rejected.returncode, 2, rejected.stderr)
            self.assertIn("replacement for excluded leader 'GPU7'", rejected.stderr)
            self.assertEqual(output.read_text(encoding="utf-8"), encoded)
