import json
import struct
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from msccl import DType, RankBuffers, load_rank_buffers, write_rank_buffers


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
    def test_writer_sets_exact_digest_metadata_and_keeps_existing_directory(self):
        with TemporaryDirectory() as folder:
            target = Path(folder) / "payloads"
            expected = RankBuffers("int32", "little", 2, ((1, -3), (), (17, 19)))
            manifest = write_rank_buffers(expected, target)
            self.assertEqual(load_rank_buffers(manifest), expected)
            original = manifest.read_bytes()
            document = json.loads(original)
            for rank, payload in enumerate(
                (struct.pack("<ii", 1, -3), b"", struct.pack("<ii", 17, 19))
            ):
                row = document["ranks"][rank]
                self.assertEqual((target / row["asset"]).read_bytes(), payload)
                self.assertEqual(row["sha256"], sha256(payload).hexdigest())
            with self.assertRaises(FileExistsError):
                write_rank_buffers(expected, target)
            self.assertEqual(manifest.read_bytes(), original)

    def test_writer_preflights_invalid_values_and_cleans_interrupted_output(self):
        valid = RankBuffers("uint8", "little", 1, ((3,), (9,)))
        invalid = RankBuffers("uint8", "little", 1, ((256,),))
        with TemporaryDirectory() as folder:
            target = Path(folder) / "payloads"
            with self.assertRaisesRegex(ValueError, "uint8 replay inputs"):
                write_rank_buffers(invalid, target)
            self.assertFalse(target.exists())
            with self.assertRaisesRegex(ValueError, "budget of 1 scalar values"):
                write_rank_buffers(valid, target, max_values=1)
            self.assertFalse(target.exists())

            original = Path.open

            def fail_late(path, *args, **kwargs):
                if path.name == "rank-1.bin":
                    raise OSError("fixture write failed")
                return original(path, *args, **kwargs)

            with (
                patch.object(Path, "open", fail_late),
                self.assertRaisesRegex(OSError, "fixture write failed"),
            ):
                write_rank_buffers(valid, target)
            self.assertFalse(target.exists())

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
