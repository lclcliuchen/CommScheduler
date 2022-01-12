# Licensed under the MIT License.

"""Read and write fixed-width scalar bytes for CPU replay."""

from struct import Struct

from .check import _finite_number
from .message import DEFAULT_MESSAGE_WORK_ITEMS
from .model import _integer
from .scalars import DType, _Arithmetic

_CODES = {
    DType.INT8: "b",
    DType.UINT8: "B",
    DType.INT32: "i",
    DType.UINT32: "I",
    DType.INT64: "q",
    DType.UINT64: "Q",
    DType.FLOAT16: "e",
    DType.BFLOAT16: "H",
    DType.FLOAT32: "f",
    DType.FLOAT64: "d",
}
_FLOAT32_BITS = Struct(">I")
_FLOAT32_BYTES = Struct(">f")


def _scalar_format(dtype, byte_order):
    arithmetic = _Arithmetic(dtype)
    if byte_order == "little":
        prefix = "<"
    elif byte_order == "big":
        prefix = ">"
    else:
        raise ValueError("buffer byte order must be little or big")
    return arithmetic, Struct(prefix + _CODES[arithmetic.dtype])


def _check_scalar_count(count, maximum):
    _integer(maximum, "scalar count budget", 1)
    if count > maximum:
        raise ValueError(f"buffer exceeds the budget of {maximum} scalar values")


def encode_scalars(
    values,
    dtype: DType | str,
    *,
    byte_order: str = "little",
    max_values: int = DEFAULT_MESSAGE_WORK_ITEMS,
) -> bytes:
    """Pack one finite numeric row in the declared datatype and byte order."""
    if not isinstance(values, (list, tuple)):
        raise TypeError("encoding requires a list or tuple of scalar values")
    _check_scalar_count(len(values), max_values)
    arithmetic, format_ = _scalar_format(dtype, byte_order)
    if any(not _finite_number(value) for value in values):
        raise ValueError("encoded scalars must be finite numbers")
    prepared = arithmetic.prepare((tuple(values),))[0]
    if arithmetic.dtype is DType.BFLOAT16:
        prepared = tuple(
            _FLOAT32_BITS.unpack(_FLOAT32_BYTES.pack(value))[0] >> 16
            for value in prepared
        )
    raw = bytearray(format_.size * len(prepared))
    for index, value in enumerate(prepared):
        format_.pack_into(raw, index * format_.size, value)
    return bytes(raw)


def decode_scalars(
    data: bytes,
    dtype: DType | str,
    *,
    byte_order: str = "little",
    max_values: int = DEFAULT_MESSAGE_WORK_ITEMS,
) -> tuple[int | float, ...]:
    """Decode an aligned finite scalar row without native-endian assumptions."""
    if not isinstance(data, bytes):
        raise TypeError("decoding requires a bytes object")
    arithmetic, format_ = _scalar_format(dtype, byte_order)
    count, remainder = divmod(len(data), format_.size)
    if remainder:
        raise ValueError("buffer byte length does not align to its scalar width")
    _check_scalar_count(count, max_values)
    values = tuple(value for (value,) in format_.iter_unpack(data))
    if arithmetic.dtype is DType.BFLOAT16:
        values = tuple(
            _FLOAT32_BYTES.unpack(_FLOAT32_BITS.pack(bits << 16))[0] for bits in values
        )
    if any(not _finite_number(value) for value in values):
        raise ValueError("decoded scalars must be finite numbers")
    return values
