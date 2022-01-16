import json
import struct
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from msccl import DType, RankBuffers, load_rank_buffers


def row_document(path, payload, elements):
    path.write_bytes(payload)
    return {
        "asset": path.name,
        "sha256": sha256(payload).hexdigest(),
        "elements": elements,
    }


def manifest_document(rows):
    return {
        "format": "msccl.rank-buffers/v2",
        "dtype": "uint32",
        "byte_order": "big",
        "elements_per_chunk": 2,
        "ranks": rows,
    }


class RankBufferTests(unittest.TestCase):
    def test_loads_big_endian_binary_and_preserves_empty_ranks(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            rows = [
                row_document(root / "rank0.bin", struct.pack(">II", 1, 2**32 - 1), 2),
                row_document(root / "rank1.bin", b"", 0),
            ]
            path = root / "buffers.json"
            path.write_text(json.dumps(manifest_document(rows)))
            expected = RankBuffers(DType.UINT32, "big", 2, ((1, 2**32 - 1), ()))
            self.assertEqual(load_rank_buffers(path), expected)

    def test_validates_aggregate_counts_whole_chunks_and_exact_size(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "buffers.json"
            row = row_document(root / "rank0.bin", bytes(8), 2)
            path.write_text(json.dumps(manifest_document([row, row])))
            with self.assertRaisesRegex(ValueError, "budget of 3 scalar values"):
                load_rank_buffers(path, max_values=3)
            path.write_text(json.dumps(manifest_document([{**row, "elements": 3}])))
            with self.assertRaisesRegex(ValueError, "does not contain whole chunks"):
                load_rank_buffers(path)
            path.write_text(json.dumps(manifest_document([{**row, "elements": 4}])))
            with self.assertRaisesRegex(ValueError, "has 8 bytes, expected 16"):
                load_rank_buffers(path)
            path.write_text(json.dumps(manifest_document([{**row, "elements": 0}])))
            with self.assertRaisesRegex(ValueError, "exceeds its size limit"):
                load_rank_buffers(path)

    def test_rejects_changed_bytes_and_duplicate_manifest_fields(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "buffers.json"
            row = row_document(root / "rank0.bin", bytes(8), 2)
            path.write_text(json.dumps(manifest_document([row])))
            (root / "rank0.bin").write_bytes(struct.pack(">II", 1, 2))
            with self.assertRaisesRegex(ValueError, "SHA-256 digest mismatch"):
                load_rank_buffers(path)
            path.write_text(
                '{"format":"msccl.rank-buffers/v2", "dtype":"int32", "dtype":"float32"}'
            )
            with self.assertRaisesRegex(ValueError, "JSON repeats key 'dtype'"):
                load_rank_buffers(path)

    def test_relative_asset_cannot_escape_manifest_directory(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            nested = root / "capture"
            nested.mkdir()
            row = row_document(root / "outside.bin", bytes(8), 2)
            path = nested / "buffers.json"
            path.write_text(
                json.dumps(manifest_document([{**row, "asset": "../outside.bin"}]))
            )
            with self.assertRaisesRegex(ValueError, "relative local .bin path"):
                load_rank_buffers(path)
            (nested / "outside.bin").symlink_to(root / "outside.bin")
            path.write_text(json.dumps(manifest_document([row])))
            with self.assertRaisesRegex(ValueError, "escapes the manifest directory"):
                load_rank_buffers(path)
