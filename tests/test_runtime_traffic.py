import unittest
from xml.etree import ElementTree as XML

from test_runtime_batches import _exchange
from test_runtime_reader import _document

from commscheduler import (
    CatalogQuery,
    Request,
    RuntimeProtocol,
    Topology,
    compile_plan,
    export_commscheduler_xml,
    inspect_runtime_traffic,
    read_commscheduler_xml,
)


class RuntimeTrafficTests(unittest.TestCase):
    def test_size_dependent_packets_and_terminal_grid_keep_true_peer_order(self):
        for protocol, payload in (
            (RuntimeProtocol.LL, 32_768),
            (RuntimeProtocol.LL128, 576_000),
        ):
            program = read_commscheduler_xml(_exchange(protocol, (3,), (3,)))
            for chunk_bytes, capacity, grids, tail, proxy_steps in (
                (payload // 4, 4, 1, payload // 4, 1),
                (payload // 2, 2, 1, payload // 2, 2),
                (payload // 2 + 2, 1, 1, payload // 2 + 2, 3),
                (payload + 2, 1, 2, 2, 6),
            ):
                with self.subTest(protocol=protocol, chunk_bytes=chunk_bytes):
                    query = CatalogQuery(
                        "alltoall", 2, 3 * chunk_bytes // 2, 2, dtype="float16"
                    )
                    traffic = inspect_runtime_traffic(program, query)
                    self.assertEqual(
                        (traffic.chunk_bytes, traffic.primitive_chunk_limit),
                        (chunk_bytes, capacity),
                    )
                    self.assertEqual(
                        (traffic.grid_iterations, traffic.last_grid_chunk_bytes),
                        (grids, tail),
                    )
                    self.assertEqual(traffic.total_payload_bytes, 6 * chunk_bytes)
                    self.assertEqual(
                        tuple(
                            (peer.channel, peer.source, peer.target)
                            for peer in traffic.by_peer
                        ),
                        ((0, 0, 1), (0, 1, 0)),
                    )
                    for peer in traffic.by_peer:
                        self.assertEqual(
                            (
                                peer.send_chunks_per_instruction,
                                peer.receive_chunks_per_instruction,
                            ),
                            ((3,), (3,)),
                        )
                        self.assertEqual(
                            (peer.primitives_per_grid, peer.proxy_steps),
                            (proxy_steps // grids, proxy_steps),
                        )
                        self.assertEqual(peer.payload_bytes, 3 * chunk_bytes)

    def test_unequal_instruction_batches_keep_both_native_counts(self):
        size = 32_768 // 2 + 1
        program = read_commscheduler_xml(
            _exchange(RuntimeProtocol.LL, (2,), (1, 1), lower=4 * size)
        )
        query = CatalogQuery("alltoall", 2, 2 * size, 1)
        traffic = inspect_runtime_traffic(program, query)
        for peer in traffic.by_peer:
            self.assertEqual(peer.send_chunks_per_instruction, (2,))
            self.assertEqual(peer.receive_chunks_per_instruction, (1, 1))
            self.assertEqual((peer.primitives_per_grid, peer.proxy_steps), (2, 2))

    def test_multiple_channels_preserve_each_directed_connection(self):
        topology = Topology.preset("complete", 3)
        plan = compile_plan(topology, Request("allreduce", 2))
        program = read_commscheduler_xml(export_commscheduler_xml(plan, protocol="LL128", channels=2))
        report = inspect_runtime_traffic(program, CatalogQuery("allreduce", 3, 6, 4))
        self.assertEqual({peer.channel for peer in report.by_peer}, {0, 1})
        self.assertEqual(
            tuple(
                (
                    peer.channel,
                    peer.source,
                    peer.target,
                    sum(peer.send_chunks_per_instruction),
                )
                for peer in report.by_peer
            ),
            program.stats.traffic,
        )

    def test_preflight_checks_protocol_dispatch_and_specialized_name(self):
        topology = Topology.preset("complete", 2)
        plan = compile_plan(topology, Request("allgather", 1))
        simple = read_commscheduler_xml(export_commscheduler_xml(plan))
        query = CatalogQuery("allgather", 2, 1, 4)
        with self.assertRaisesRegex(
            TypeError, "requires a RuntimeProgram and CatalogQuery"
        ):
            inspect_runtime_traffic(simple, None)
        with self.assertRaisesRegex(ValueError, "requires LL or LL128"):
            inspect_runtime_traffic(simple, query)
        large = read_commscheduler_xml(export_commscheduler_xml(plan, protocol="LL", max_bytes=1 << 34))
        with self.assertRaisesRegex(
            ValueError, "bytes exceed the selector's signed integer range"
        ):
            inspect_runtime_traffic(large, CatalogQuery("allgather", 2, 1 << 28, 4))
        exchange = XML.fromstring(_exchange(RuntimeProtocol.LL, (1,), (1,)))
        exchange.set("name", "2D")
        with self.assertRaisesRegex(
            ValueError, "2D AllToAll selects a different execution path"
        ):
            inspect_runtime_traffic(
                read_commscheduler_xml(_document(exchange)), CatalogQuery("alltoall", 2, 1, 4)
            )
