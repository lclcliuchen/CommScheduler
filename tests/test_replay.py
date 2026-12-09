import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from commscheduler import (
    Plan,
    Reduce,
    Request,
    Slot,
    Topology,
    Transfer,
    compile_plan,
    export_commscheduler_xml,
    pad_custom_plan,
    read_commscheduler_xml,
    replay_plan,
    stock_request,
    verify_runtime_replay,
)
from commscheduler.io import plan_document


class ReferenceReplayTests(unittest.TestCase):
    def test_cli_runs_plan_and_native_xml_with_the_same_aligned_inputs(self):
        plan = compile_plan(Topology.preset("line", 2), Request("allgather", 1))
        runtime = export_commscheduler_xml(plan)
        with TemporaryDirectory() as folder:
            schedule = Path(folder) / "source.json"
            xml = Path(folder) / "program.xml"
            schedule.write_text(json.dumps(plan_document(plan)))
            xml.write_text(runtime)
            args = [
                sys.executable,
                "-m",
                "commscheduler",
                "replay",
                str(schedule),
                "--inputs",
                "-",
                "--elements-per-chunk",
                "2",
            ]
            expected = [[2, 3, 5, 7]] * 2
            rows = json.dumps([[2, 3], [5, 7]])
            reference = subprocess.run(
                args, input=rows, check=True, text=True, capture_output=True
            )
            self.assertEqual(json.loads(reference.stdout)["values"], expected)
            comparison = subprocess.run(
                [*args, "--xml", str(xml)],
                input=rows,
                check=True,
                text=True,
                capture_output=True,
            )
            report = json.loads(comparison.stdout)
            self.assertEqual(report["runtime"]["values"], expected)
            self.assertEqual(
                report["reference"]["origins"], report["runtime"]["origins"]
            )

    def test_cli_replays_padded_bundle_with_logical_origin_offsets(self):
        topology = Topology.preset("line", 3)
        plan = compile_plan(topology, stock_request("gather", 3, root=1))
        with TemporaryDirectory() as folder:
            schedule = Path(folder) / "source.json"
            artifact = Path(folder) / "bundle.json"
            schedule.write_text(json.dumps(plan_document(plan)))
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "commscheduler",
                    "export-padded",
                    str(schedule),
                    "-o",
                    str(artifact),
                ],
                check=True,
                text=True,
                capture_output=True,
            )
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "commscheduler",
                    "replay",
                    str(schedule),
                    "--inputs",
                    "-",
                    "--padded",
                    str(artifact),
                ],
                input="[[3], [5], [7]]",
                check=True,
                capture_output=True,
                text=True,
            )
            report = json.loads(completed.stdout)
            self.assertEqual(report["reference"]["values"], [[], [3, 5, 7], []])
            self.assertEqual(report["runtime"]["values"], report["reference"]["values"])
            self.assertEqual(
                report["runtime"]["origins"][1],
                [[{"rank": rank, "index": 0}] for rank in range(3)],
            )

    def test_flat_source_offsets_and_values_are_recovered_per_scalar(self):
        plan = compile_plan(Topology.preset("complete", 2), Request("allgather", 2))
        inputs = ((3, 7, 11, 13), (17, 19, 23, 29))
        result = replay_plan(plan, inputs, elements_per_chunk=2)
        self.assertEqual(result.values, ((3, 7, 11, 13, 17, 19, 23, 29),) * 2)
        self.assertEqual(
            result.origins,
            (tuple((Slot(rank, index),) for rank in range(2) for index in range(4)),)
            * 2,
        )
        self.assertEqual((result.stats.rounds, result.stats.transfers), (2, 4))
        self.assertEqual(
            replay_plan(plan, ((3, 11), (17, 23))).values,
            replay_plan(plan, ((3, 11), (17, 23))).values,
        )

    def test_runtime_comparison_validates_a_whole_aligned_message(self):
        plan = compile_plan(Topology.preset("line", 2), Request("reduce-scatter", 1))
        xml = read_commscheduler_xml(export_commscheduler_xml(plan, protocol="LL128"))
        comparison = verify_runtime_replay(
            plan, xml, ((1, 2, 3, 4), (10, 20, 30, 40)), elements_per_chunk=2
        )
        self.assertEqual(comparison.reference.values, ((11, 22), (33, 44)))
        self.assertEqual(comparison.runtime.origins, comparison.reference.origins)
        self.assertEqual(comparison.runtime.message_bytes, 16)
        self.assertEqual(comparison.runtime.grid_iterations, 1)

    def test_padded_replay_preserves_empty_rows_and_explicit_output_order(self):
        topology = Topology.preset("line", 3)
        plan = compile_plan(topology, stock_request("gather", 3, root=1))
        bundle = pad_custom_plan(plan)
        xml = read_commscheduler_xml(export_commscheduler_xml(bundle.plan))
        inputs = ((3, 7), (11, 13), (19, 23))
        result = verify_runtime_replay(
            plan, xml, inputs, layout=bundle.layout, elements_per_chunk=2
        )
        self.assertEqual(result.reference.values, ((), (3, 7, 11, 13, 19, 23), ()))
        self.assertEqual(
            result.runtime.origins,
            (
                (),
                tuple((Slot(rank, index),) for rank in range(3) for index in range(2)),
                (),
            ),
        )
        other = pad_custom_plan(
            compile_plan(topology, stock_request("gather", 3, root=2))
        )
        with self.assertRaisesRegex(ValueError, "logical request differs"):
            verify_runtime_replay(
                plan, xml, inputs, layout=other.layout, elements_per_chunk=2
            )

    def test_single_rank_padded_host_comparison(self):
        plan = compile_plan(Topology(1, ()), stock_request("gather", 1, root=0))
        padded = pad_custom_plan(plan)
        match = verify_runtime_replay(plan, padded.plan, ((13,),), layout=padded.layout)
        self.assertEqual(match.runtime.values, ((13,),))
        self.assertEqual(match.runtime.program_name, "host")

    def test_reference_detects_real_change_in_float_accumulation_order(self):
        topology = Topology.preset("complete", 3)
        request = Request("allreduce", 1)
        a, b, c, pair, total = (Slot(0, index) for index in range(5))

        def grouped(first, last):
            return Plan(
                topology,
                request,
                (
                    (Transfer(Slot(1, 0), b), Transfer(Slot(2, 0), c)),
                    (Reduce((a, first), pair),),
                    (Reduce((pair, last), total),),
                    (Transfer(total, Slot(1, 1)), Transfer(total, Slot(2, 1))),
                ),
                ((4,), (1,), (1,)),
            )

        reference = grouped(b, c)
        runtime = read_commscheduler_xml(export_commscheduler_xml(grouped(c, b)))
        self.assertEqual(
            verify_runtime_replay(
                reference, runtime, ((13,), (-13,), (1,))
            ).runtime.values,
            ((1,),) * 3,
        )
        with self.assertRaisesRegex(ValueError, "values differ at rank 0 scalar 0"):
            verify_runtime_replay(reference, runtime, ((1e16,), (-1e16,), (1.0,)))

    def test_mismatched_topology_malformed_inputs_and_work_limits(self):
        request = Request("allgather", 1)
        plan = compile_plan(Topology.preset("line", 3), request)
        other = compile_plan(Topology.preset("complete", 3), request)
        runtime = read_commscheduler_xml(export_commscheduler_xml(other))
        with self.assertRaisesRegex(ValueError, "directed links are missing"):
            verify_runtime_replay(plan, runtime, ((2,), (3,), (5,)))
        with self.assertRaisesRegex(ValueError, "requires 2 runtime input values"):
            replay_plan(plan, ((2,), (3,), (5,)), elements_per_chunk=2)
        with self.assertRaisesRegex(ValueError, "finite numbers"):
            replay_plan(plan, ((float("nan"),), (3,), (5,)))
        with self.assertRaisesRegex(ValueError, "exceeds its work budget"):
            replay_plan(plan, ((2,), (3,), (5,)), max_work_items=1)
