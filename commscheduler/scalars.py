# Licensed under the MIT License.

"""Fixed-width scalar arithmetic for CPU replay."""

from enum import StrEnum
from math import copysign, isfinite, ldexp


class DType(StrEnum):
    INT8 = "int8"
    UINT8 = "uint8"
    INT32 = "int32"
    UINT32 = "uint32"
    INT64 = "int64"
    UINT64 = "uint64"
    FLOAT16 = "float16"
    FLOAT32 = "float32"
    FLOAT64 = "float64"
    BFLOAT16 = "bfloat16"


_INTEGER_FORMATS = {
    DType.INT8: (1, True),
    DType.UINT8: (1, False),
    DType.INT32: (4, True),
    DType.UINT32: (4, False),
    DType.INT64: (8, True),
    DType.UINT64: (8, False),
}

# Byte width, significand bits, and normal exponent limits.
_FLOAT_FORMATS = {
    DType.FLOAT16: (2, 11, -14, 15),
    DType.BFLOAT16: (2, 8, -126, 127),
    DType.FLOAT32: (4, 24, -126, 127),
    DType.FLOAT64: (8, 53, -1022, 1023),
}


def _round_binary(value, spec):
    _, precision, lowest, highest = spec
    if type(value) is float:
        if not isfinite(value):
            raise OverflowError
        numerator, denominator = value.as_integer_ratio()
        sign = copysign(1.0, value)
    else:
        numerator, denominator = value, 1
        sign = -1.0 if value < 0 else 1.0
    magnitude = abs(numerator)
    if not magnitude:
        return copysign(0.0, sign)

    shift = denominator.bit_length() - 1
    exponent = magnitude.bit_length() - 1 - shift
    if exponent > highest:
        raise OverflowError
    # Keep the spacing fixed below the minimum normal value. Work from the
    # exact dyadic input so a large integer never rounds via a wider float.
    spacing = max(exponent, lowest) - (precision - 1)
    drop = spacing + shift
    if drop > 0:
        units, discarded = divmod(magnitude, 1 << drop)
        half = 1 << (drop - 1)
        if discarded > half or (discarded == half and units % 2):
            units += 1
    else:
        units = magnitude << -drop
    if units and units.bit_length() - 1 + spacing > highest:
        raise OverflowError
    return copysign(ldexp(float(units), spacing), sign)


class _Arithmetic:
    def __init__(self, dtype):
        self.dtype = DType(dtype)
        self.float_format = _FLOAT_FORMATS.get(self.dtype)
        if self.float_format is not None:
            self.element_bytes = self.float_format[0]
        else:
            self.element_bytes, signed = _INTEGER_FORMATS[self.dtype]
            self.span = 1 << (8 * self.element_bytes)
            self.minimum = -(self.span // 2) if signed else 0

    def _rounded(self, value):
        try:
            return _round_binary(value, self.float_format)
        except OverflowError as error:
            raise ValueError(f"{self.dtype} replay arithmetic overflowed") from error

    def prepare(self, rows):
        if self.float_format is not None:
            return tuple(tuple(self._rounded(value) for value in row) for row in rows)
        maximum = self.minimum + self.span
        if any(
            type(value) is not int or not self.minimum <= value < maximum
            for row in rows
            for value in row
        ):
            raise ValueError(
                f"{self.dtype} replay inputs must be integers in [{self.minimum}, {maximum - 1}]"
            )
        return rows

    def _sum(self, values):
        if self.float_format is None:
            return (sum(values) - self.minimum) % self.span + self.minimum
        operands = iter(values)
        total = next(operands)
        for operand in operands:
            total = self._rounded(total + operand)
        return total

    def sum_chunks(self, chunks):
        return tuple(self._sum(values) for values in zip(*chunks, strict=True))


def _element_bytes(dtype, requested):
    if dtype is None:
        return 4 if requested is None else requested
    arithmetic = _Arithmetic(dtype)
    width = arithmetic.element_bytes
    if requested is not None and requested != width:
        raise ValueError(
            f"{arithmetic.dtype} replay requires {width} bytes per element"
        )
    return width
