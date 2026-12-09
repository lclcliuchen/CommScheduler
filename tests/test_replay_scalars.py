import math
import struct
import unittest

from commscheduler import (
    DType,
    Plan,
    Reduce,
    Request,
    Slot,
    Topology,
    Transfer,
    compile_plan,
    replay_plan,
)
from commscheduler.authoring import DType as AuthoredDType


def local_plan():
    return compile_plan(Topology(1, ()), Request("allreduce", 1))


def sum_at_root(ranks):
    topology = Topology.preset("complete", ranks)
    request = Request("allreduce", 1)
    total = Slot(0, ranks)
    return Plan(
        topology,
        request,
        (
            tuple(Transfer(Slot(rank, 0), Slot(0, rank)) for rank in range(1, ranks)),
            (Reduce(tuple(Slot(0, rank) for rank in range(ranks)), total),),
            tuple(Transfer(total, Slot(rank, 1)) for rank in range(1, ranks)),
        ),
        ((ranks,), *((1,),) * (ranks - 1)),
    )


class ScalarReplayTests(unittest.TestCase):
    def test_float_rounding_matches_struct_for_finite_boundaries(self):
        self.assertIs(DType, AuthoredDType)
        plan = local_plan()
        values = (
            0.0,
            -0.0,
            -(2.0**-25),
            2.0**-24,
            1.0 + 2.0**-11,
            1.0 + 3 * 2.0**-11,
            -65504.0,
            65504.0,
        )
        for dtype, encoding in (
            (DType.FLOAT16, "e"),
            (DType.FLOAT32, "f"),
            (DType.FLOAT64, "d"),
        ):
            with self.subTest(dtype=dtype):
                expected = struct.pack(f">{len(values)}{encoding}", *values)
                result = replay_plan(
                    plan, (values,), elements_per_chunk=len(values), dtype=dtype
                )
                self.assertEqual(
                    struct.pack(f">{len(values)}{encoding}", *result.values[0]),
                    expected,
                )

    def test_bfloat16_ties_and_subnormals(self):
        values = (1.0 + 2.0**-8, 1.0 + 3 * 2.0**-8, 2.0**-133, -(2.0**-134))
        result = replay_plan(
            local_plan(), (values,), elements_per_chunk=4, dtype="bfloat16"
        )
        self.assertEqual(result.values, ((1.0, 1.0 + 2.0**-6, 2.0**-133, -0.0),))
        self.assertEqual(math.copysign(1.0, result.values[0][-1]), -1.0)

    def test_large_integer_conversion_avoids_double_rounding(self):
        middle = 2**100 + 2**76
        result = replay_plan(
            local_plan(),
            ((middle + 1, middle, middle - 1),),
            elements_per_chunk=3,
            dtype="float32",
        )
        self.assertEqual(
            result.values, ((float(2**100 + 2**77), float(2**100), float(2**100)),)
        )

    def test_rounds_each_float_addition_and_wraps_integer_sums(self):
        typed = replay_plan(
            sum_at_root(3), ((2**24,), (1,), (-(2**24),)), dtype="float32"
        )
        untyped = replay_plan(sum_at_root(3), ((2**24,), (1,), (-(2**24),)))
        self.assertEqual((typed.values, untyped.values), (((0.0,),) * 3, ((1,),) * 3))
        self.assertEqual(typed.origins, untyped.origins)
        for dtype, high, expected in (
            ("int8", 127, -128),
            ("uint8", 255, 0),
            ("int64", 2**63 - 1, -(2**63)),
            ("uint64", 2**64 - 1, 0),
        ):
            with self.subTest(dtype=dtype):
                actual = replay_plan(sum_at_root(2), ((high,), (1,)), dtype=dtype)
                self.assertEqual(actual.values, ((expected,), (expected,)))

    def test_rejects_width_overflow_and_noninteger_typed_inputs(self):
        plan = local_plan()
        with self.assertRaisesRegex(ValueError, "float16 replay arithmetic overflowed"):
            replay_plan(plan, ((65520,),), dtype="float16")
        with self.assertRaisesRegex(ValueError, "float16 replay arithmetic overflowed"):
            replay_plan(sum_at_root(2), ((65504,), (65504,)), dtype="float16")
        with self.assertRaisesRegex(ValueError, "uint8 replay inputs must be integers"):
            replay_plan(plan, ((-1,),), dtype="uint8")
        with self.assertRaisesRegex(ValueError, "int32 replay inputs must be integers"):
            replay_plan(plan, ((1.0,),), dtype="int32")
