import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from test_cli import command
from test_runtime_reader import _block, _document, _simple, _step

from msccl import (
    CatalogQuery,
    CustomRequest,
    Slot,
    read_msccl_xml,
    simulate_runtime_message,
    simulate_runtime_program,
    validate_runtime_program,
)
from msccl.io import custom_collective_document


def _custom_accumulator():
    xml = _simple("custom", 2, [(2, 0, 0), (2, 0, 0), (2, 2, 0)])
    _step(_block(xml[0], send=2), "s", source=("i", 0))
    _step(_block(xml[1], send=2), "s", source=("i", 1))
    initial = _block(xml[2], recv=0)
    _step(initial, "rrc", source=("i", 1), target=("i", 1), publish=1)
    next_ = _block(xml[2], recv=1)
    _step(next_, "rrc", source=("i", 1), target=("i", 1), wait=(0, 0), publish=1)
    output = _block(xml[2])
    _step(output, "cpy", source=("i", 1), target=("o", 0), wait=(1, 0))
    _step(output, "cpy", source=("i", 0), target=("o", 1))
    request = CustomRequest(
        (2, 2, 2), ((), (), ((Slot(0, 0), Slot(1, 1), Slot(2, 1)), (Slot(2, 0),)))
    )
    return xml, request


class CustomMutableInputTests(unittest.TestCase):
    def test_accumulation_can_mix_declared_input_offsets_and_keeps_host_inputs(self):
        root, contract = _custom_accumulator()
        xml = _document(root)
        with self.assertRaisesRegex(ValueError, "may not write its input buffer"):
            read_msccl_xml(xml)
        program = read_msccl_xml(xml, allow_input_writes=True)
        with self.assertRaisesRegex(ValueError, "requires a CustomRequest"):
            validate_runtime_program(program)
        self.assertTrue(
            validate_runtime_program(program, request=contract).mutates_inputs
        )
        inputs = [[19, 37], [41, 11], [27, 20]]
        saved = [row.copy() for row in inputs]
        result = simulate_runtime_program(program, inputs, request=contract)
        self.assertEqual(result.values, ((), (), (50, 27)))
        self.assertEqual(result.origins, contract.output_sources)
        self.assertEqual(inputs, saved)

        left, middle, right = ((19, 17, 37, 33), (41, 43, 11, 13), (27, 29, 20, 22))
        without = CatalogQuery("custom", 3, 4, 4, request=contract, dtype="int32")
        with self.assertRaisesRegex(ValueError, "writes to its separate input buffer"):
            simulate_runtime_message(program, without, (left, middle, right))
        permit = CatalogQuery(
            "custom", 3, 4, 4, request=contract, dtype="int32", allow_input_writes=True
        )
        result = simulate_runtime_message(program, permit, (left, middle, right))
        self.assertEqual(result.values, ((), (), (50, 52, 27, 29)))
        self.assertEqual(result.origins[2][1], (Slot(0, 1), Slot(1, 3), Slot(2, 3)))

    def test_combining_permissions_from_different_outputs_cannot_authorize_one_write(
        self,
    ):
        xml, _ = _custom_accumulator()
        disjoint = CustomRequest(
            (2, 2, 2), ((), (), ((Slot(0, 0), Slot(2, 1)), (Slot(1, 1), Slot(2, 1))))
        )
        program = read_msccl_xml(_document(xml), allow_input_writes=True)
        with self.assertRaisesRegex(
            ValueError, "fit one declared output's contributors"
        ):
            validate_runtime_program(program, request=disjoint)

    def test_a_mutable_input_needs_a_local_wait_and_a_same_slot_accumulation(self):
        xml, request = _custom_accumulator()
        second = xml[2][1][0]
        second.set("depid", "-1")
        second.set("deps", "-1")
        unordered = read_msccl_xml(_document(xml), allow_input_writes=True)
        with self.assertRaisesRegex(ValueError, "without ordering"):
            validate_runtime_program(unordered, request=request)
        second.set("type", "r")
        with self.assertRaisesRegex(ValueError, "same input slot"):
            read_msccl_xml(_document(xml), allow_input_writes=True)

    def test_cli_reads_a_mutable_custom_program_only_with_the_contract_and_opt_in(self):
        xml, request = _custom_accumulator()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "sum.xml"
            path.write_text(_document(xml), encoding="utf-8")
            spec = Path(folder) / "spec.json"
            spec.write_text(
                json.dumps(custom_collective_document(request)), encoding="utf-8"
            )
            denied = command("check-xml", path, "--spec", spec)
            self.assertEqual(denied.returncode, 2, denied.stderr)
            self.assertIn("may not write its input buffer", denied.stderr)
            checked = command("check-xml", path, "--spec", spec, "--allow-input-writes")
            self.assertEqual(checked.returncode, 0, checked.stderr)
            self.assertTrue(json.loads(checked.stdout)["mutates_inputs"])
