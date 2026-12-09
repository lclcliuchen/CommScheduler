import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from commscheduler import (
    CatalogQuery,
    DType,
    Request,
    Slot,
    Topology,
    compile_plan,
    export_commscheduler_xml,
    pad_custom_plan,
    read_commscheduler_xml,
    replay_runtime_message,
    stock_request,
    verify_runtime_replay,
)
from commscheduler.io import plan_document


def runtime_program(collective, *, protocol="Simple"):
    plan = compile_plan(Topology.preset("line", 2), Request(collective, 1))
    return read_commscheduler_xml(export_commscheduler_xml(plan, protocol=protocol))


class TypedRuntimeTests(unittest.TestCase):
    def test_cli_datatype_sets_both_the_arithmetic_and_message_size(self):
        plan = compile_plan(Topology.preset("line", 2), Request("allreduce", 1))
        with TemporaryDirectory() as folder:
            source = Path(folder) / "plan.json"
            xml = Path(folder) / "program.xml"
            source.write_text(json.dumps(plan_document(plan)))
            xml.write_text(export_commscheduler_xml(plan))
            args = [
                sys.executable,
                "-m",
                "commscheduler",
                "replay",
                str(source),
                "--xml",
                str(xml),
                "--inputs",
                "-",
                "--dtype",
                "float16",
            ]
            run = subprocess.run(
                args, input="[[2048], [1]]", check=True, text=True, capture_output=True
            )
            report = json.loads(run.stdout)
            self.assertEqual(report["dtype"], "float16")
            self.assertEqual(report["reference"]["values"], [[2048.0], [2048.0]])
            self.assertEqual(report["runtime"]["message_bytes"], 2)
            fail = subprocess.run(
                [*args, "--element-bytes", "4"],
                input="[[2048], [1]]",
                check=False,
                text=True,
                capture_output=True,
            )
            self.assertIn("float16 replay requires 2 bytes", fail.stderr)

    def test_reference_and_runtime_infer_one_byte_width_for_a_datatype(self):
        topology = Topology.preset("line", 2)
        plan = compile_plan(topology, Request("allreduce", 1))
        runtime = read_commscheduler_xml(export_commscheduler_xml(plan, protocol="LL128"))
        inputs = ((2048, 2050), (1, 1))
        comparison = verify_runtime_replay(
            plan, runtime, inputs, elements_per_chunk=2, dtype="float16"
        )
        self.assertEqual(comparison.reference.values, ((2048.0, 2052.0),) * 2)
        self.assertEqual(comparison.runtime.values, comparison.reference.values)
        self.assertEqual(comparison.runtime.message_bytes, 4)
        with self.assertRaisesRegex(ValueError, "float16 replay requires 2 bytes"):
            verify_runtime_replay(
                plan,
                runtime,
                inputs,
                elements_per_chunk=2,
                dtype="float16",
                element_bytes=4,
            )

    def test_typed_padded_paths_preserve_contributors_and_physical_bytes(self):
        for ranks in (1, 2):
            with self.subTest(ranks=ranks):
                plan = compile_plan(
                    Topology.preset("line", ranks),
                    stock_request("gather", ranks, root=ranks - 1),
                )
                padded = pad_custom_plan(plan)
                runtime = (
                    padded.plan
                    if ranks == 1
                    else read_commscheduler_xml(export_commscheduler_xml(padded.plan))
                )
                inputs = tuple((1 + (2 * rank + 1) * 2.0**-8,) for rank in range(ranks))
                expected = ((),) * (ranks - 1) + ((1.0, 1.0 + 2.0**-6)[:ranks],)
                result = verify_runtime_replay(
                    plan, runtime, inputs, layout=padded.layout, dtype="bfloat16"
                )
                self.assertEqual(result.reference.values, expected)
                self.assertEqual(result.runtime.values, expected)
                self.assertEqual(result.runtime.message_bytes, 2 * ranks)
                self.assertEqual(result.runtime.origins, result.reference.origins)

    def test_ll128_runtime_rounds_each_scalar_in_its_aligned_chunk(self):
        program = runtime_program("allreduce", protocol="LL128")
        inputs = ((2**24, 2**24 + 2), (1, 1))
        query = CatalogQuery("allreduce", 2, 2, 4)
        rounded = replay_runtime_message(program, query, inputs, dtype=DType.FLOAT32)
        plain = replay_runtime_message(program, query, inputs)
        self.assertEqual(rounded.values, ((16777216.0, 16777220.0),) * 2)
        self.assertEqual(plain.values, ((16777217, 16777219),) * 2)
        self.assertEqual(rounded.origins, plain.origins)
        self.assertEqual((rounded.elements_per_chunk, rounded.grid_iterations), (2, 1))

    def test_simple_runtime_accumulates_in_the_requested_integer_width(self):
        program = runtime_program("allreduce")
        query = CatalogQuery("allreduce", 2, 2, 1)
        result = replay_runtime_message(
            program, query, ((255, 254), (2, 1)), dtype="uint8"
        )
        self.assertEqual(result.values, ((1, 255),) * 2)
        self.assertEqual(
            result.origins[0], ((Slot(0, 0), Slot(1, 0)), (Slot(0, 1), Slot(1, 1)))
        )
        with self.assertRaisesRegex(ValueError, "float16 replay requires 2 bytes"):
            replay_runtime_message(
                program, query, ((255, 254), (2, 1)), dtype="float16"
            )

    def test_bfloat16_input_rounding_is_visible_on_pure_copies(self):
        program = runtime_program("allgather")
        query = CatalogQuery("allgather", 2, 1, 2)
        result = replay_runtime_message(
            program, query, ((1 + 2.0**-8,), (1 + 3 * 2.0**-8,)), dtype="bfloat16"
        )
        self.assertEqual(result.values, ((1.0, 1.0 + 2.0**-6),) * 2)
