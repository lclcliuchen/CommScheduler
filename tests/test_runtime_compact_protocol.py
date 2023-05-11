import unittest
from xml.etree import ElementTree as XML

from msccl import (
    CatalogQuery,
    CustomRequest,
    Link,
    Request,
    RuntimeProtocol,
    Slot,
    Topology,
    compile_plan,
    export_msccl_xml,
    inspect_custom_launch,
    read_msccl_xml,
    simulate_runtime_message,
    verify_runtime_replay,
)


class CompactProtocolTests(unittest.TestCase):
    def test_out_of_place_custom_receive_sum_uses_no_scratch_for_both_low_latency_protocols(
        self,
    ):
        topology = Topology(3, (Link(0, 2),))
        request = CustomRequest((1, 0, 1), ((), (), ((Slot(0, 0), Slot(2, 0)),)))
        plan = compile_plan(topology, request)
        for protocol in (RuntimeProtocol.LL, RuntimeProtocol.LL128):
            with self.subTest(protocol=protocol):
                xml = export_msccl_xml(
                    plan,
                    protocol=protocol,
                    compact=True,
                    max_scratch_slots=0,
                    max_bytes=1 << 20,
                )
                program = read_msccl_xml(xml)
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
                xml = export_msccl_xml(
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
                program = read_msccl_xml(xml)
                query = CatalogQuery("allgather", 3, 2, 4, dtype="int32")
                checked = simulate_runtime_message(program, query, inputs)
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
        fallback = export_msccl_xml(plan, compact=True, protocol="LL128")
        ordinary = export_msccl_xml(plan, protocol="LL128")
        self.assertEqual(fallback, ordinary)
