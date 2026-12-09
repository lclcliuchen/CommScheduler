import math
import struct
import unittest

from commscheduler import decode_scalars, encode_scalars


class BinaryScalarTests(unittest.TestCase):
    def test_integer_formats_preserve_signed_and_unsigned_extrema(self):
        for dtype, code, values in (
            ("int8", "b", (-128, 127)),
            ("uint8", "B", (0, 255)),
            ("int32", "i", (-(2**31), 2**31 - 1)),
            ("uint32", "I", (0, 2**32 - 1)),
            ("int64", "q", (-(2**63), 2**63 - 1)),
            ("uint64", "Q", (0, 2**64 - 1)),
        ):
            for order, prefix in (("little", "<"), ("big", ">")):
                with self.subTest(dtype=dtype, order=order):
                    reference = struct.pack(f"{prefix}2{code}", *values)
                    self.assertEqual(
                        encode_scalars(values, dtype, byte_order=order), reference
                    )
                    self.assertEqual(
                        decode_scalars(reference, dtype, byte_order=order), values
                    )

    def test_bfloat16_bit_patterns_and_signed_zero(self):
        values = (1.0 + 2.0**-8, 1.0 + 3 * 2.0**-8, -0.0, 2.0**-133)
        big = bytes.fromhex("3f80 3f82 8000 0001")
        little = bytes.fromhex("803f 823f 0080 0100")
        self.assertEqual(encode_scalars(values, "bfloat16", byte_order="big"), big)
        self.assertEqual(encode_scalars(values, "bfloat16"), little)
        self.assertEqual(
            decode_scalars(little, "bfloat16"), (1.0, 1.0 + 2.0**-6, -0.0, 2.0**-133)
        )
        self.assertEqual(
            math.copysign(1.0, decode_scalars(big, "bfloat16", byte_order="big")[2]),
            -1.0,
        )

    def test_regular_float_encoding_matches_the_datatype_after_rounding(self):
        for dtype, fmt in (("float16", "e"), ("float32", "f"), ("float64", "d")):
            with self.subTest(dtype=dtype):
                source = (3.5, 3.5 + 2.0**-13, -0.0)
                reference = struct.pack(f"<3{fmt}", *source)
                self.assertEqual(encode_scalars(source, dtype), reference)
                self.assertEqual(
                    decode_scalars(reference, dtype),
                    struct.unpack(f"<3{fmt}", reference),
                )

    def test_scalar_lengths_and_finite_value_contract(self):
        self.assertEqual(decode_scalars(b"", "float64"), ())
        self.assertEqual(encode_scalars((), "float64"), b"")
        with self.assertRaisesRegex(ValueError, "byte length does not align"):
            decode_scalars(b"\x00\x00\x00", "float32")
        with self.assertRaisesRegex(ValueError, "decoded scalars must be finite"):
            decode_scalars(bytes.fromhex("807f"), "bfloat16")
        with self.assertRaisesRegex(ValueError, "encoded scalars must be finite"):
            encode_scalars((float("nan"),), "float64")
        with self.assertRaisesRegex(ValueError, "byte order must be little or big"):
            decode_scalars(b"", "float32", byte_order="native")
        with self.assertRaisesRegex(ValueError, "budget of 1 scalar values"):
            encode_scalars((1, 2), "int32", max_values=1)
        with self.assertRaisesRegex(ValueError, "budget of 1 scalar values"):
            decode_scalars(bytes(8), "int32", max_values=1)
