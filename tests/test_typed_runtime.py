import unittest

from msccl import (
    CatalogQuery,
    DType,
    Request,
    Slot,
    Topology,
    compile_plan,
    export_msccl_xml,
    read_msccl_xml,
    simulate_runtime_message,
)


def runtime_program(collective, *, protocol="Simple"):
    plan = compile_plan(Topology.preset("line", 2), Request(collective, 1))
    return read_msccl_xml(export_msccl_xml(plan, protocol=protocol))


class TypedRuntimeTests(unittest.TestCase):
    def test_ll128_runtime_rounds_each_scalar_in_its_aligned_chunk(self):
        program = runtime_program("allreduce", protocol="LL128")
        inputs = ((2**24, 2**24 + 2), (1, 1))
        query = CatalogQuery("allreduce", 2, 2, 4)
        rounded = simulate_runtime_message(program, query, inputs, dtype=DType.FLOAT32)
        plain = simulate_runtime_message(program, query, inputs)
        self.assertEqual(rounded.values, ((16777216.0, 16777220.0),) * 2)
        self.assertEqual(plain.values, ((16777217, 16777219),) * 2)
        self.assertEqual(rounded.origins, plain.origins)
        self.assertEqual((rounded.elements_per_chunk, rounded.grid_iterations), (2, 1))

    def test_simple_runtime_accumulates_in_the_requested_integer_width(self):
        program = runtime_program("allreduce")
        query = CatalogQuery("allreduce", 2, 2, 1)
        result = simulate_runtime_message(
            program, query, ((255, 254), (2, 1)), dtype="uint8"
        )
        self.assertEqual(result.values, ((1, 255),) * 2)
        self.assertEqual(
            result.origins[0], ((Slot(0, 0), Slot(1, 0)), (Slot(0, 1), Slot(1, 1)))
        )
        with self.assertRaisesRegex(ValueError, "float16 replay requires 2 bytes"):
            simulate_runtime_message(
                program, query, ((255, 254), (2, 1)), dtype="float16"
            )

    def test_bfloat16_input_rounding_is_visible_on_pure_copies(self):
        program = runtime_program("allgather")
        query = CatalogQuery("allgather", 2, 1, 2)
        result = simulate_runtime_message(
            program, query, ((1 + 2.0**-8,), (1 + 3 * 2.0**-8,)), dtype="bfloat16"
        )
        self.assertEqual(result.values, ((1.0, 1.0 + 2.0**-6),) * 2)
