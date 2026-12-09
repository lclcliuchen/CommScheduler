import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as XML

from test_runtime_protocol import _entry
from test_runtime_reader import _block, _document, _simple, _step

from commscheduler import (
    CatalogQuery,
    Plan,
    Reduce,
    Request,
    RuntimeCatalog,
    RuntimeProtocol,
    Slot,
    Topology,
    Transfer,
    compile_plan,
    export_commscheduler_xml,
    read_commscheduler_xml,
    replay_runtime_message,
    validate_runtime_program,
)
from commscheduler.io import plan_document


def _exchange(protocol, send_counts, receive_counts, *, lower=0, upper=128 * 1024**2):
    width = sum(send_counts)
    chunks = width * 2
    root = _simple("alltoall", chunks, [(chunks, chunks, 0)] * 2)
    root.set("proto", protocol.value)
    root.set("minBytes", str(lower))
    root.set("maxBytes", str(upper))
    for rank, peer in ((0, 1), (1, 0)):
        block = _block(root[rank], peer, peer)
        for opcode, counts in (("s", send_counts), ("r", receive_counts)):
            index = width * peer
            for count in counts:
                if opcode == "s":
                    _step(block, "s", source=("i", index), count=count)
                else:
                    _step(block, "r", target=("o", index), count=count)
                index += count
        _step(
            _block(root[rank]),
            "cpy",
            source=("i", width * rank),
            target=("o", width * rank),
            count=width,
        )
    return _document(root)


def _batched_reduce():
    topology = Topology.preset("line", 2, capacity=3)
    request = Request("allreduce", 3)
    return Plan(
        topology,
        request,
        (
            tuple(Transfer(Slot(1, index), Slot(0, 3 + index)) for index in range(3)),
            tuple(
                Reduce((Slot(0, index), Slot(0, 3 + index)), Slot(0, 6 + index))
                for index in range(3)
            ),
            tuple(
                Transfer(Slot(0, 6 + index), Slot(1, 3 + index)) for index in range(3)
            ),
        ),
        ((6, 7, 8), (3, 4, 5)),
    )


class RuntimeBatchTests(unittest.TestCase):
    def test_batched_exchange_width_changes_split_exactly_at_step_boundaries(self):
        plan = compile_plan(
            Topology.preset("line", 2, capacity=3), Request("alltoall", 3)
        )
        protocol = RuntimeProtocol.LL
        document = export_commscheduler_xml(
            plan, protocol=protocol, batch=True, max_bytes=1 << 20
        )
        program = read_commscheduler_xml(document)
        self.assertEqual(program._batch_profiles, (1, 2, 3))
        self.assertEqual(
            [
                element.get("cnt")
                for element in XML.fromstring(document).findall(".//step[@type='s']")
            ],
            ["3", "3"],
        )
        catalog = RuntimeCatalog((_entry(document, "batched"),))
        for width, cap, grids in (
            (1365, 3, 1),
            (1366, 2, 1),
            (2048, 2, 1),
            (2049, 1, 1),
            (4097, 1, 2),
        ):
            with self.subTest(width=width):
                lane = 3 * width
                inputs = [
                    list(range(2 * lane)),
                    list(range(100_000, 100_000 + 2 * lane)),
                ]
                result = replay_runtime_message(
                    catalog,
                    CatalogQuery("alltoall", 2, lane, 8, protocol=protocol),
                    inputs,
                )
                self.assertEqual(
                    (result.primitive_chunk_limit, result.grid_iterations), (cap, grids)
                )
                for rank, row in enumerate(result.values):
                    self.assertEqual(
                        row,
                        tuple(
                            value
                            for peer in inputs
                            for value in peer[rank * lane : rank * lane + lane]
                        ),
                    )
                    self.assertTrue(
                        all(
                            origins == (Slot(sender, rank * lane + index % lane),)
                            for index, origins in enumerate(result.origins[rank])
                            for sender in (index // lane,)
                        )
                    )

    def test_grouped_fifo_fits_only_while_the_xml_window_excludes_unit_packets(self):
        protocol = RuntimeProtocol.LL128
        advertised = 32 * (576000 // 2) + 1
        narrow = _exchange(protocol, (2,) * 8, (2,) * 8, upper=advertised)
        program = read_commscheduler_xml(narrow)
        self.assertEqual(program._batch_profiles, (2,))
        validate_runtime_program(program)
        with self.assertRaisesRegex(ValueError, "batch limit 1:.*FIFO cycle"):
            read_commscheduler_xml(_exchange(protocol, (2,) * 8, (2,) * 8))

    def test_asymmetric_xml_batches_match_only_when_physical_sizes_pair(self):
        protocol = RuntimeProtocol.LL
        min_single = 4 * (32768 // 2 + 1)
        narrow = _exchange(protocol, (2,), (1, 1), lower=min_single)
        program = read_commscheduler_xml(narrow)
        self.assertEqual(program._batch_profiles, (1,))
        validate_runtime_program(program)
        with self.assertRaisesRegex(
            ValueError, "batch limit 2:.*primitive counts do not pair"
        ):
            read_commscheduler_xml(_exchange(protocol, (2,), (1, 1)))
        with self.assertRaisesRegex(ValueError, "has no aligned message"):
            read_commscheduler_xml(_exchange(protocol, (2,), (2,), lower=5, upper=6))
        with (
            patch("commscheduler.runtime_reader._MAX_BATCH_PROFILE_EVENTS", 16),
            self.assertRaisesRegex(ValueError, "CPU profile event limit"),
        ):
            read_commscheduler_xml(_exchange(protocol, (2,), (2,)))

    def test_inplace_batch_preserves_alias_through_multiple_grids_and_rejects_overlap(
        self,
    ):
        plan = _batched_reduce()
        batched = export_commscheduler_xml(
            plan, protocol="LL", inplace=True, batch=True, max_bytes=1 << 20
        )
        program = read_commscheduler_xml(batched)
        self.assertEqual(program._batch_profiles, (1, 2, 3))
        width = 8199
        count = 3 * width
        inputs = [list(range(count)), list(range(100_000, 100_000 + count))]
        replay = replay_runtime_message(
            program, CatalogQuery("allreduce", 2, count, 8, inplace=True), inputs
        )
        self.assertEqual((replay.grid_iterations, replay.primitive_chunk_limit), (3, 1))
        self.assertEqual(
            replay.values, (tuple(100_000 + 2 * index for index in range(count)),) * 2
        )

        root = XML.fromstring(batched)
        copy = next(
            step
            for step in root.iter("step")
            if step.get("dstbuf") == "o" and step.get("cnt") == "3"
        )
        copy.set("srcbuf", "i")
        copy.set("srcoff", "1")
        copy.set("cnt", "2")
        with self.assertRaisesRegex(ValueError, "overlapping input and output ranges"):
            read_commscheduler_xml(_document(root))

    def test_cli_export_and_runtime_replay_report_batching(self):
        command = [sys.executable, "-m", "commscheduler"]
        root = Path(__file__).resolve().parents[1]
        plan = _batched_reduce()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "batch.xml"
            subprocess.run(
                [
                    *command,
                    "export",
                    "-",
                    "--format",
                    "commscheduler-xml",
                    "--protocol",
                    "LL",
                    "--inplace",
                    "--batch",
                    "-o",
                    str(path),
                ],
                cwd=root,
                input=json.dumps(plan_document(plan)),
                text=True,
                check=True,
            )
            self.assertIn('cnt="3"', path.read_text())
            completed = subprocess.check_output(
                [
                    *command,
                    "replay-message",
                    "allreduce",
                    "--xml",
                    str(path),
                    "--ranks",
                    "2",
                    "--count",
                    "3",
                    "--element-bytes",
                    "8",
                    "--inplace",
                    "--inputs",
                    "-",
                ],
                cwd=root,
                input="[[1,2,3],[4,5,6]]",
                text=True,
            )
        result = json.loads(completed)
        self.assertEqual(result["values"], [[5, 7, 9]] * 2)
        self.assertEqual(result["primitive_chunk_limit"], 71)


if __name__ == "__main__":
    unittest.main()
