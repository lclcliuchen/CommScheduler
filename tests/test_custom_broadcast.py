import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from test_cli import command

from commscheduler import (
    Request,
    Slot,
    Topology,
    broadcast_as_custom_plan,
    compile_plan,
    export_commscheduler_xml,
    read_commscheduler_xml,
    replay_plan,
    verify_runtime_replay,
)
from commscheduler.io import plan_document, read_plan


class CustomBroadcastTests(unittest.TestCase):
    def test_every_root_keeps_the_same_buffers_slots_and_directed_schedule(self):
        graph = Topology.preset("ring", 3)
        values = (17, -9, 21, -13)
        for root in range(3):
            with self.subTest(root=root):
                plan = compile_plan(graph, Request("broadcast", 2, root=root))
                lowered = broadcast_as_custom_plan(plan)
                self.assertEqual(lowered.topology, plan.topology)
                self.assertEqual(
                    (lowered.rounds, lowered.outputs), (plan.rounds, plan.outputs)
                )
                self.assertEqual(
                    lowered.request.input_counts,
                    tuple(2 if r == root else 0 for r in range(3)),
                )
                inputs = tuple(values if rank == root else () for rank in range(3))
                reference = replay_plan(
                    plan, inputs, dtype="int32", elements_per_chunk=2
                )
                program = read_commscheduler_xml(export_commscheduler_xml(lowered))
                self.assertEqual(program.stats.collective, "custom")
                verified = verify_runtime_replay(
                    lowered, program, inputs, dtype="int32", elements_per_chunk=2
                ).runtime
                expected_origins = tuple((Slot(root, at),) for at in range(4))
                self.assertEqual(verified.values, reference.values)
                self.assertEqual(verified.origins, (expected_origins,) * 3)

    def test_lowering_rejects_a_wrong_collective_and_an_invalid_broadcast(self):
        graph = Topology.preset("line", 2)
        gather = compile_plan(graph, Request("allgather", 1))
        with self.assertRaisesRegex(ValueError, "built-in broadcast plan"):
            broadcast_as_custom_plan(gather)
        with self.assertRaisesRegex(TypeError, "requires a Plan"):
            broadcast_as_custom_plan(gather.request)
        broadcast = compile_plan(graph, Request("broadcast", 2, root=1))
        damaged = replace(broadcast, outputs=((1, 0), broadcast.outputs[1]))
        with self.assertRaisesRegex(ValueError, "incorrect collective provenance"):
            broadcast_as_custom_plan(damaged)
        with self.assertRaisesRegex(ValueError, "fixed root"):
            export_commscheduler_xml(broadcast)

    def test_cli_exports_and_replays_a_lowered_broadcast_from_stdin(self):
        graph = Topology.preset("line", 3)
        plan = compile_plan(graph, Request("broadcast", 2, root=2))
        with TemporaryDirectory() as folder:
            parent = Path(folder)
            schedule, xml = parent / "custom.json", parent / "broadcast.xml"
            converted = command(
                "lower-broadcast",
                "-",
                "-o",
                schedule,
                stdin=json.dumps(plan_document(plan)),
            )
            self.assertEqual(converted.returncode, 0, converted.stderr)
            self.assertEqual(
                read_plan(json.loads(schedule.read_text(encoding="utf-8"))),
                broadcast_as_custom_plan(plan),
            )
            exported = command("export", schedule, "--format", "commscheduler-xml", "-o", xml)
            self.assertEqual(exported.returncode, 0, exported.stderr)
            inputs = [[], [], [17, 23, 31, 47]]
            checked = command(
                "replay",
                schedule,
                "--xml",
                xml,
                "--dtype",
                "int32",
                "--elements-per-chunk",
                2,
                "--inputs",
                "-",
                stdin=json.dumps(inputs),
            )
            self.assertEqual(checked.returncode, 0, checked.stderr)
            report = json.loads(checked.stdout)
            self.assertEqual(report["runtime"]["values"], [inputs[2]] * 3)
            self.assertEqual(
                report["runtime"]["origins"],
                [[[{"rank": 2, "index": i}] for i in range(4)]] * 3,
            )
