# Licensed under the MIT License.

"""Read and write fixed-width scalar bytes for CPU replay."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from struct import Struct

from .check import _finite_number
from .io import (
    _array,
    _decode_unique_json,
    _local_asset_parts,
    _read_local_file,
    _record,
)
from .message import DEFAULT_MESSAGE_WORK_ITEMS
from .model import _integer
from .scalars import DType, _Arithmetic

RANK_BUFFER_FORMAT = "commscheduler.rank-buffers/v2"
_MAX_MANIFEST_BYTES = 512 * 1024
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


@dataclass(frozen=True, slots=True)
class RankBuffers:
    """Per-rank scalar rows with a common datatype and chunk width."""

    dtype: DType | str
    byte_order: str
    elements_per_chunk: int
    values: tuple[tuple[int | float, ...], ...]

    def __post_init__(self):
        arithmetic, _ = _scalar_format(self.dtype, self.byte_order)
        object.__setattr__(self, "dtype", arithmetic.dtype)
        _integer(self.elements_per_chunk, "elements per chunk", 1)
        if (
            not isinstance(self.values, tuple)
            or not self.values
            or any(not isinstance(row, tuple) for row in self.values)
        ):
            raise TypeError("rank buffers require a nonempty tuple of rank tuples")
        if any(len(row) % self.elements_per_chunk for row in self.values):
            raise ValueError("rank buffers do not contain whole chunks")


def load_rank_buffers(
    path: str | Path, *, max_values: int = DEFAULT_MESSAGE_WORK_ITEMS
) -> RankBuffers:
    """Load a local manifest and check every byte count and SHA-256 digest."""
    manifest = Path(path).resolve()
    encoded = _read_local_file(manifest, _MAX_MANIFEST_BYTES, "rank buffer manifest")
    fields = _record(
        _decode_unique_json(encoded, "rank buffer manifest"),
        "rank buffer manifest",
        ("format", "dtype", "byte_order", "elements_per_chunk", "ranks"),
    )
    if fields["format"] != RANK_BUFFER_FORMAT:
        raise ValueError(f"expected rank buffer format {RANK_BUFFER_FORMAT}")
    byte_order, chunk_width = fields["byte_order"], fields["elements_per_chunk"]
    arithmetic, format_ = _scalar_format(fields["dtype"], byte_order)
    _integer(chunk_width, "elements per chunk", 1)
    files = []
    counts = 0
    for rank, row in enumerate(_array(fields["ranks"], "rank buffer entries")):
        entry = _record(row, "rank buffer entry", ("asset", "sha256", "elements"))
        count = entry["elements"]
        _integer(count, f"rank {rank} element count", 0)
        if count % chunk_width:
            raise ValueError(f"rank {rank} does not contain whole chunks")
        counts += count
        _check_scalar_count(counts, max_values)
        names = _local_asset_parts(entry["asset"], ".bin", "rank buffer asset")
        asset = manifest.parent.joinpath(*names).resolve()
        if not asset.is_relative_to(manifest.parent):
            raise ValueError("rank buffer asset escapes the manifest directory")
        files.append((asset, count * format_.size, entry["sha256"]))
    if not files:
        raise ValueError("rank buffer manifest requires at least one rank")

    rows = []
    for rank, (asset, size, digest) in enumerate(files):
        raw = _read_local_file(asset, size, f"rank {rank} buffer")
        if len(raw) != size:
            raise ValueError(
                f"rank {rank} buffer has {len(raw)} bytes, expected {size}"
            )
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"rank {rank} buffer SHA-256 digest mismatch")
        rows.append(
            decode_scalars(
                raw, arithmetic.dtype, byte_order=byte_order, max_values=max_values
            )
        )
    return RankBuffers(arithmetic.dtype, byte_order, chunk_width, tuple(rows))


def write_rank_buffers(
    buffers: RankBuffers,
    directory: str | Path,
    *,
    max_values: int = DEFAULT_MESSAGE_WORK_ITEMS,
) -> Path:
    """Publish rank files and their digest manifest in a new directory."""
    if not isinstance(buffers, RankBuffers):
        raise TypeError("buffer output requires RankBuffers")
    # Each rank's SHA-256 alone takes 64 bytes in the manifest.
    if 64 * len(buffers.values) > _MAX_MANIFEST_BYTES:
        raise ValueError("rank buffer manifest exceeds its size limit")
    _check_scalar_count(sum(map(len, buffers.values)), max_values)
    encoded = tuple(
        encode_scalars(
            row, buffers.dtype, byte_order=buffers.byte_order, max_values=max_values
        )
        for row in buffers.values
    )
    entries = [
        {
            "asset": f"rank-{rank}.bin",
            "sha256": sha256(payload).hexdigest(),
            "elements": len(row),
        }
        for rank, (row, payload) in enumerate(zip(buffers.values, encoded, strict=True))
    ]
    document = {
        "format": RANK_BUFFER_FORMAT,
        "dtype": buffers.dtype.value,
        "byte_order": buffers.byte_order,
        "elements_per_chunk": buffers.elements_per_chunk,
        "ranks": entries,
    }
    manifest_bytes = (json.dumps(document, indent=2) + "\n").encode()
    if len(manifest_bytes) > _MAX_MANIFEST_BYTES:
        raise ValueError("rank buffer manifest exceeds its size limit")
    target = Path(directory)
    target.mkdir()
    manifest = target / "buffers.json"
    staged = target / ".buffers.json.tmp"
    written = []
    try:
        for entry, payload in zip(entries, encoded, strict=True):
            path = target / entry["asset"]
            with path.open("xb") as stream:
                written.append(path)
                stream.write(payload)
        with staged.open("xb") as stream:
            written.append(staged)
            stream.write(manifest_bytes)
        staged.replace(manifest)
    except OSError as error:
        try:
            for path in written:
                path.unlink(missing_ok=True)
            target.rmdir()
        except OSError as cleanup:
            error.add_note(f"rank buffer cleanup failed ({cleanup})")
        raise
    return manifest
