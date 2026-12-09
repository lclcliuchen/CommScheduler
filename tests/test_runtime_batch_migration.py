import unittest
from xml.etree import ElementTree as XML

from test_runtime_batches import _exchange
from test_runtime_reader import _block, _document, _step

from commscheduler import (
    CatalogQuery,
    Request,
    RuntimeProtocol,
    Slot,
    Topology,
    compile_plan,
    export_commscheduler_xml,
    inspect_runtime_traffic,
    read_commscheduler_xml,
    relabel_commscheduler_xml,
    replay_runtime_message,
)


def _line_exchange():
    graph = Topology.preset("line", 4, capacity=3)
    return export_commscheduler_xml(
        compile_plan(graph, Request("alltoall", 1)), protocol="LL128", batch=True
    )


class RuntimeBatchMigrationTests(unittest.TestCase):
    def test_selective_split_keeps_unaffected_groups_and_pairs_both_endpoints(self):
        original = _line_exchange()
        moving = (1, 2, 3, 0)
        selective = relabel_commscheduler_xml(original, moving, split_crossings=True)
        self.assertEqual(selective.split_instructions, 2)
        query = CatalogQuery("alltoall", 4, 2, 4, dtype="int32")
        report = inspect_runtime_traffic(read_commscheduler_xml(selective.xml), query)
        kept = next(
            peer for peer in report.by_peer if (peer.source, peer.target) == (0, 3)
        )
        self.assertEqual(kept.send_chunks_per_instruction, (2, 1))
        self.assertEqual(kept.receive_chunks_per_instruction, (2, 1))
        self.assertEqual(sum(peer.proxy_steps for peer in report.by_peer), 19)
        self.assertEqual(report.total_payload_bytes, 160)

        source = tuple(
            tuple(rank * 100 + offset for offset in range(8)) for rank in range(4)
        )
        moved_inputs = selective.pack_inputs(source, elements_per_chunk=2)
        restored = selective.restore_replay(
            replay_runtime_message(read_commscheduler_xml(selective.xml), query, moved_inputs)
        )
        baseline = replay_runtime_message(read_commscheduler_xml(original), query, source)
        self.assertEqual(
            (restored.values, restored.origins), (baseline.values, baseline.origins)
        )

    def test_selective_splits_only_at_noncontiguous_boundaries_in_a_local_batch(self):
        root = XML.fromstring(_line_exchange())
        gpu = root[0]
        start = int(gpu.get("s_chunks"))
        gpu.set("s_chunks", str(start + 3))
        writer = _block(gpu)
        _step(writer, "cpy", source=("i", 1), target=("s", start), count=3, publish=1)
        reader = _block(gpu)
        gpu.set("s_chunks", str(start + 4))
        _step(
            reader,
            "cpy",
            source=("s", start + 2),
            target=("s", start + 3),
            wait=(int(writer.get("id")), 0),
        )
        moved = relabel_commscheduler_xml(_document(root), (2, 0, 1, 3), split_crossings=True)
        writer, reader = XML.fromstring(moved.xml)[2][-2:]
        self.assertEqual([step.get("cnt") for step in writer], ["2", "1"])
        self.assertEqual([step.get("srcoff") for step in writer], ["0", "3"])
        self.assertEqual([step.get("hasdep") for step in writer], ["0", "1"])
        self.assertEqual(reader[0].get("deps"), "1")
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            relabel_commscheduler_xml(
                _document(root), (2, 0, 1, 3), split_batches=True, split_crossings=True
            )
        with self.assertRaisesRegex(TypeError, "split_crossings must be a boolean"):
            relabel_commscheduler_xml(_document(root), (2, 0, 1, 3), split_crossings=1)

    def test_splits_a_live_forwarding_exchange_and_preserves_all_source_offsets(self):
        original = _line_exchange()
        mapping = (1, 2, 3, 0)
        with self.assertRaisesRegex(
            ValueError, "src access spans reordered peer segments"
        ):
            relabel_commscheduler_xml(original, mapping)
        moved = relabel_commscheduler_xml(original, mapping, split_batches=True)
        self.assertGreater(moved.split_instructions, 0)
        program = read_commscheduler_xml(moved.xml)
        stocks = CatalogQuery("alltoall", 4, 2, 4, dtype="int32")
        source = tuple(
            tuple(rank * 100 + offset for offset in range(8)) for rank in range(4)
        )
        shape = tuple(
            tuple((Slot(src, dst * 2 + lane),) for src in range(4) for lane in range(2))
            for dst in range(4)
        )
        values = tuple(
            tuple(source[slot.rank][slot.index] for (slot,) in row) for row in shape
        )
        restored = moved.restore_replay(
            replay_runtime_message(
                program, stocks, moved.pack_inputs(source, elements_per_chunk=2)
            )
        )
        self.assertEqual((restored.values, restored.origins), (values, shape))
        self.assertTrue(
            all(
                int(step.get("cnt")) <= 1
                for step in XML.fromstring(moved.xml).iter("step")
            )
        )

        old_work = inspect_runtime_traffic(read_commscheduler_xml(original), stocks)
        new_work = inspect_runtime_traffic(program, stocks)
        self.assertEqual(new_work.total_payload_bytes, old_work.total_payload_bytes)
        self.assertGreater(
            sum(peer.proxy_steps for peer in new_work.by_peer),
            sum(peer.proxy_steps for peer in old_work.by_peer),
        )

    def test_waits_reference_the_last_expanded_instruction_and_keep_zero_offsets(self):
        root = XML.fromstring(_line_exchange())
        gpu = root[0]
        scratch = int(gpu.get("s_chunks"))
        gpu.set("s_chunks", str(scratch + 3))
        writer = _block(gpu)
        _step(writer, "cpy", source=("i", 1), target=("s", scratch), count=2, publish=1)
        reader = _block(gpu)
        _step(
            reader,
            "cpy",
            source=("s", scratch + 1),
            target=("s", scratch + 2),
            wait=(int(writer.get("id")), 0),
        )
        gpu[0].set("id", "-0")
        moved = relabel_commscheduler_xml(_document(root), (1, 2, 3, 0), split_batches=True)
        writer, reader = XML.fromstring(moved.xml)[1][-2:]
        self.assertEqual([step.get("hasdep") for step in writer], ["0", "1"])
        self.assertEqual([step.get("srcoff") for step in writer], ["2", "3"])
        self.assertEqual(
            (reader[0].get("depid"), reader[0].get("deps")), (writer.get("id"), "1")
        )

    def test_split_rejects_a_fifo_that_needs_the_original_groups(self):
        protocol = RuntimeProtocol.LL128
        maximum = 32 * (576_000 // 2) + 1
        narrow = _exchange(protocol, (2,) * 8, (2,) * 8, upper=maximum)
        accepted = relabel_commscheduler_xml(narrow, (0, 1))
        self.assertEqual(accepted.split_instructions, 0)
        with self.assertRaisesRegex(ValueError, "bounded peer FIFO cycle"):
            relabel_commscheduler_xml(narrow, (0, 1), split_batches=True)

    def test_split_reports_block_step_limit_before_returning_xml(self):
        graph = Topology.preset("complete", 2, capacity=36)
        plan = compile_plan(graph, Request("alltoall", 36))
        root = XML.fromstring(export_commscheduler_xml(plan))
        gpu = root[0]
        scratch = int(gpu.get("s_chunks"))
        gpu.set("s_chunks", str(scratch + 71))
        block = _block(gpu)
        for _ in range(4):
            _step(block, "cpy", source=("i", 0), target=("s", scratch), count=71)
        document = _document(root)
        relabel_commscheduler_xml(document, (0, 1))
        with self.assertRaisesRegex(
            ValueError, "splitting rank 0 block 3 exceeds 256 steps"
        ):
            relabel_commscheduler_xml(document, (0, 1), split_batches=True)
        with self.assertRaisesRegex(TypeError, "split_batches must be a boolean"):
            relabel_commscheduler_xml(document, (0, 1), split_batches=1)
