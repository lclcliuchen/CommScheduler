import unittest
from collections import defaultdict
from importlib.util import find_spec
from xml.etree import ElementTree as XML

from commscheduler import (
    CatalogQuery,
    CustomRequest,
    Link,
    Request,
    RuntimeProtocol,
    Slot,
    Topology,
    compile_plan,
    export_commscheduler_xml,
    inspect_custom_launch,
    read_commscheduler_xml,
    replay_runtime_message,
    verify_runtime_replay,
)


class CompactProtocolTests(unittest.TestCase):
    def test_capacity_one_ring_keeps_each_peer_fifo_under_a_new_block_order(self):
        ranks, chunks = 3, 9
        plan = compile_plan(
            Topology.preset("ring", ranks), Request("allgather", chunks)
        )
        flows = defaultdict(list)
        memory = {
            Slot(rank, i): rank * chunks + i
            for rank in range(ranks)
            for i in range(chunks)
        }
        for round_ in plan.rounds:
            for transfer in round_:
                payload = memory[transfer.source]
                flows[transfer.source.rank, transfer.target.rank].append(payload)
                memory[transfer.target] = payload
        self.assertEqual(tuple(map(len, flows.values())), (18, 18, 18))

        inputs = tuple(
            tuple(rank * 100 + i for i in range(chunks)) for rank in range(ranks)
        )
        for protocol in RuntimeProtocol:
            with self.subTest(protocol=protocol):
                xml = export_commscheduler_xml(
                    plan, protocol=protocol, compact=True, max_scratch_slots=0
                )
                program = read_commscheduler_xml(xml)
                self.assertEqual(program.stats.threadblocks, (1, 1, 1))
                observed = defaultdict(list)
                for gpu in XML.fromstring(xml):
                    rank = int(gpu.get("id"))
                    block = gpu[0]
                    target = int(block.get("send"))
                    for step in block:
                        if step.get("type") == "s":
                            self.assertEqual(step.get("srcbuf"), "i")
                            observed[rank, target].append(
                                rank * chunks + int(step.get("srcoff"))
                            )
                        elif step.get("type") == "rcs":
                            observed[rank, target].append(int(step.get("dstoff")))
                self.assertEqual(observed, flows)
                verified = verify_runtime_replay(
                    plan, program, inputs, dtype="int32"
                ).runtime
                self.assertEqual(
                    verified.values,
                    (tuple(value for row in inputs for value in row),) * ranks,
                )

    def test_four_rank_ring_splits_forwarding_to_keep_one_block_and_zero_scratch(
        self,
    ):
        plan = compile_plan(Topology.preset("ring", 4), Request("allgather", 2))
        document = export_commscheduler_xml(
            plan, protocol="LL128", compact=True, max_scratch_bytes=0
        )
        program = read_commscheduler_xml(document)
        self.assertEqual(program.stats.threadblocks, (1, 1, 1, 1))
        for gpu in XML.fromstring(document):
            initialized = set()
            forwards = 0
            for step in gpu[0]:
                if step.get("type") == "r":
                    initialized.add(step.get("dstoff"))
                if step.get("type") == "s" and step.get("srcbuf") == "o":
                    forwards += 1
                    self.assertIn(step.get("srcoff"), initialized)
            self.assertEqual(forwards, 4)
        values = tuple(tuple(100 * rank + i for i in range(2)) for rank in range(4))
        checked = verify_runtime_replay(plan, program, values, dtype="int32").runtime
        self.assertEqual(
            checked.values, (tuple(value for row in values for value in row),) * 4
        )

    @unittest.skipUnless(
        find_spec("z3"), "minimum-round ring planning requires z3-solver"
    )
    def test_exact_capacity_one_ring_keeps_the_round_bound_and_the_same_wire_traffic(
        self,
    ):
        plan = compile_plan(
            Topology.preset("ring", 3),
            Request("allgather", 2),
            routing="exact",
            max_rounds=4,
        )
        before = read_commscheduler_xml(export_commscheduler_xml(plan, protocol="LL"))
        compact = read_commscheduler_xml(export_commscheduler_xml(plan, protocol="LL", compact=True))
        self.assertEqual(len(plan.rounds), 4)
        self.assertEqual(before.stats.threadblocks, (3, 3, 3))
        self.assertEqual(compact.stats.threadblocks, (1, 1, 1))
        self.assertEqual(compact.stats.traffic, before.stats.traffic)
        data = ((1, 2), (3, 4), (5, 6))
        result = verify_runtime_replay(plan, compact, data, dtype="int32").runtime
        self.assertEqual(result.values, ((1, 2, 3, 4, 5, 6),) * 3)

    def test_out_of_place_custom_receive_sum_uses_no_scratch_for_both_low_latency_protocols(
        self,
    ):
        topology = Topology(3, (Link(0, 2),))
        request = CustomRequest((1, 0, 1), ((), (), ((Slot(0, 0), Slot(2, 0)),)))
        plan = compile_plan(topology, request)
        for protocol in (RuntimeProtocol.LL, RuntimeProtocol.LL128):
            with self.subTest(protocol=protocol):
                xml = export_commscheduler_xml(
                    plan,
                    protocol=protocol,
                    compact=True,
                    max_scratch_slots=0,
                    max_bytes=1 << 20,
                )
                program = read_commscheduler_xml(xml)
                self.assertEqual(program.stats.scratch_chunks, (0, 0, 0))
                self.assertEqual(program.stats.instructions, (1, 0, 1))
                self.assertFalse(program.stats.inplace)
                self.assertFalse(program.stats.mutates_inputs)
                self.assertEqual(
                    XML.fromstring(xml).find(".//step[@type='rrc']").get("dstbuf"), "o"
                )
                width = (
                    protocol.data_bytes_per_step // 8 + 1
                    if protocol is RuntimeProtocol.LL
                    else 3
                )
                values = (
                    tuple(range(width)),
                    (),
                    tuple(10 + index for index in range(width)),
                )
                replay = verify_runtime_replay(
                    plan, program, values, dtype="int64", elements_per_chunk=width
                ).runtime
                self.assertEqual(
                    replay.values[2], tuple(10 + 2 * index for index in range(width))
                )
                self.assertEqual(
                    replay.origins[2],
                    tuple((Slot(0, at), Slot(2, at)) for at in range(width)),
                )
                self.assertEqual(
                    replay.grid_iterations, 2 if protocol is RuntimeProtocol.LL else 1
                )
                launch = inspect_custom_launch(
                    program, request, count=width, dtype="int64"
                )
                self.assertEqual(
                    tuple(rank.written_input_chunks for rank in launch.by_rank),
                    ((), (), ()),
                )

    def test_ring_keeps_unbatched_local_copies_and_accepts_explicit_batches(self):
        topology = Topology(3, (Link(0, 1, 2), Link(1, 2, 2), Link(2, 0, 2)))
        plan = compile_plan(topology, Request("allgather", 2))
        inputs = tuple((rank * 10, rank * 10 + 1) for rank in range(3))
        for batch, count in ((False, "1"), (True, "2")):
            with self.subTest(batch=batch):
                xml = export_commscheduler_xml(
                    plan,
                    protocol="LL128",
                    compact=True,
                    batch=batch,
                    max_scratch_slots=0,
                )
                root = XML.fromstring(xml)
                self.assertSetEqual(
                    {step.get("cnt") for step in root.findall(".//step[@type='cpy']")},
                    {count},
                )
                self.assertIsNotNone(root.find(".//step[@type='rcs']"))
                program = read_commscheduler_xml(xml)
                query = CatalogQuery("allgather", 3, 2, 4, dtype="int32")
                checked = replay_runtime_message(program, query, inputs)
                self.assertEqual(
                    checked.values, (tuple(item for row in inputs for item in row),) * 3
                )
                self.assertEqual(
                    checked.origins[0],
                    tuple(
                        (Slot(rank, offset),)
                        for rank in range(3)
                        for offset in range(2)
                    ),
                )

    def test_ineligible_multiple_peer_layout_falls_back_to_the_checked_lowering(self):
        plan = compile_plan(
            Topology.preset("complete", 3, capacity=3), Request("allreduce", 3)
        )
        fallback = export_commscheduler_xml(plan, compact=True, protocol="LL128")
        ordinary = export_commscheduler_xml(plan, protocol="LL128")
        self.assertEqual(fallback, ordinary)
