import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from test_cli import command
from test_runtime_reader import _block, _document, _simple, _step

from commscheduler import (
    CustomRequest,
    Request,
    Slot,
    Topology,
    broadcast_as_custom_plan,
    compile_plan,
    export_commscheduler_xml,
    inspect_custom_launch,
    read_commscheduler_xml,
)
from commscheduler.io import plan_document


def _broadcast():
    return broadcast_as_custom_plan(
        compile_plan(Topology.preset("line", 3), Request("broadcast", 2, root=2))
    )


class CustomLaunchTests(unittest.TestCase):
    def test_pointer_backing_and_payload_are_distinct_for_rooted_buffers(self):
        plan = _broadcast()
        program = read_commscheduler_xml(export_commscheduler_xml(plan, max_bytes=65))
        for dtype, size in (("int32", 4), ("float16", 2)):
            with self.subTest(dtype=dtype):
                launch = inspect_custom_launch(
                    program, plan.request, count=4, dtype=dtype, topology=plan.topology
                )
                self.assertEqual(
                    (launch.count, launch.message_bytes, launch.elements_per_chunk),
                    (4, 4 * size, 2),
                )
                self.assertEqual(
                    tuple(rank.input_elements for rank in launch.by_rank), (0, 0, 4)
                )
                self.assertEqual(
                    tuple(rank.output_elements for rank in launch.by_rank), (4, 4, 4)
                )
                self.assertEqual(
                    tuple(rank.send_allocation_bytes for rank in launch.by_rank),
                    (size, size, 4 * size),
                )
                self.assertEqual(
                    tuple(rank.receive_allocation_bytes for rank in launch.by_rank),
                    (4 * size,) * 3,
                )

    def test_exact_call_and_registration_scratch_have_different_byte_counts(self):
        root = _simple("custom", 2, [(2, 2, 1), (0, 2, 3)])
        root.set("maxBytes", "101")
        copy = _block(root[0])
        _step(copy, "cpy", source=("i", 0), target=("o", 0), count=2)
        _step(_block(root[0], send=1), "s", source=("i", 0), count=2)
        _step(_block(root[1], recv=0), "r", target=("o", 0), count=2)
        request = CustomRequest((2, 0), (((Slot(0, 0),), (Slot(0, 1),)),) * 2)
        report = inspect_custom_launch(
            read_commscheduler_xml(_document(root)), request, count=6, dtype="int32"
        )
        self.assertEqual(tuple(rank.scratch_bytes for rank in report.by_rank), (12, 36))
        self.assertEqual(
            tuple(rank.registered_scratch_bytes for rank in report.by_rank), (50, 151)
        )

        root.set("maxBytes", str((1 << 63) - 1))
        with self.assertRaisesRegex(
            ValueError, "rank 1 exceeds the native scratch byte range"
        ):
            inspect_custom_launch(
                read_commscheduler_xml(_document(root)), request, count=6, dtype="int32"
            )

    def test_rejects_a_mismatched_provenance_layout_and_invalid_call_size(self):
        plan = _broadcast()
        program = read_commscheduler_xml(export_commscheduler_xml(plan, max_bytes=65))
        for count, pattern in (
            (5, "divide evenly"),
            (18, "outside the runtime XML byte window"),
            (1 << 31, "signed integer"),
        ):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, pattern):
                inspect_custom_launch(program, plan.request, count=count, dtype="int32")
        reversed_contract = CustomRequest(
            plan.request.input_counts,
            tuple(row[::-1] for row in plan.request.output_sources),
        )
        with self.assertRaisesRegex(ValueError, "provenance"):
            inspect_custom_launch(program, reversed_contract, count=4, dtype="int32")
        with self.assertRaisesRegex(ValueError, "required directed links are missing"):
            inspect_custom_launch(
                program, plan.request, count=4, dtype="int32", topology=Topology(3, ())
            )
        with self.assertRaisesRegex(TypeError, "requires a RuntimeProgram"):
            inspect_custom_launch(plan, plan.request, count=4, dtype="int32")
        stock = compile_plan(Topology.preset("line", 2), Request("allgather", 2))
        with self.assertRaisesRegex(ValueError, "requires custom runtime XML"):
            inspect_custom_launch(
                read_commscheduler_xml(export_commscheduler_xml(stock)),
                plan.request,
                count=4,
                dtype="int32",
            )
        local = _simple("custom", 1, [(1, 1, 0)])
        _step(_block(local[0]), "cpy", source=("i", 0), target=("o", 0))
        with self.assertRaisesRegex(ValueError, "at least two ranks"):
            inspect_custom_launch(
                read_commscheduler_xml(_document(local)), plan.request, count=4, dtype="int32"
            )

    def test_cli_reports_device_byte_lengths_without_launching(self):
        plan = _broadcast()
        with TemporaryDirectory() as folder:
            file = Path(folder) / "custom.xml"
            file.write_text(export_commscheduler_xml(plan), encoding="utf-8")
            result = command(
                "check-custom-launch",
                "-",
                "--xml",
                file,
                "--count",
                4,
                "--dtype",
                "int32",
                stdin=json.dumps(plan_document(plan)),
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["entry_point"], "ncclCustomCollective")
            self.assertEqual(report["reduction_op"], "ncclSum")
            self.assertEqual(report["count"], 4)
            self.assertEqual(
                [entry["send_allocation_bytes"] for entry in report["by_rank"]],
                [4, 4, 16],
            )
            dropped = command(
                "check-custom-launch",
                "-",
                "--xml",
                "-",
                "--count",
                4,
                "--dtype",
                "int32",
            )
            self.assertEqual(dropped.returncode, 2, dropped.stderr)
            self.assertIn("only one input document", dropped.stderr)
