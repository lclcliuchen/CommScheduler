import unittest
from dataclasses import replace
from xml.etree import ElementTree as XML

from test_runtime_mutable import _legacy_reduce_scatter
from test_runtime_reader import _document

from commscheduler import (
    CatalogQuery,
    Request,
    Topology,
    broadcast_as_custom_plan,
    compile_plan,
    export_commscheduler_xml,
    inspect_stock_launch,
    read_commscheduler_xml,
)


def _program(collective, ranks=3, chunks=2, **xml_options):
    graph = Topology.preset("ring", ranks)
    plan = compile_plan(graph, Request(collective, chunks))
    return read_commscheduler_xml(export_commscheduler_xml(plan, **xml_options))


class StockLaunchTests(unittest.TestCase):
    def test_stock_pointer_extents_follow_collective_and_rank(self):
        options = (
            ("allreduce", "ncclAllReduce", 4, 4, True),
            ("allgather", "ncclAllGather", 4, 12, True),
            ("reduce-scatter", "ncclReduceScatter", 12, 4, True),
            ("alltoall", "ncclAllToAll", 12, 12, False),
        )
        for collective, entry, inputs, outputs, supports_alias in options:
            for inplace in range(1 + supports_alias):
                with self.subTest(collective=collective, inplace=inplace):
                    program = _program(collective, inplace=bool(inplace), max_bytes=97)
                    query = CatalogQuery(
                        collective, 3, 4, 2, inplace=bool(inplace), dtype="float16"
                    )
                    launch = inspect_stock_launch(program, query)
                    self.assertEqual(
                        (launch.entry_point, launch.count, launch.elements_per_chunk),
                        (entry, 4, 2),
                    )
                    self.assertEqual(launch.total_elements, max(inputs, outputs))
                    self.assertEqual(launch.message_bytes, max(inputs, outputs) * 2)
                    if collective == "allgather":
                        self.assertEqual(
                            (launch.selection_count, launch.selection_unit),
                            (launch.message_bytes, "bytes"),
                        )
                    else:
                        self.assertEqual(
                            (launch.selection_count, launch.selection_unit),
                            (launch.total_elements, "elements"),
                        )
                    self.assertIsNone(launch.grid_iterations)
                    self.assertIsNone(launch.primitive_chunk_limit)
                    for rank in launch.by_rank:
                        send = (
                            8 * rank.rank
                            if inplace and collective == "allgather"
                            else 0
                        )
                        receive = (
                            8 * rank.rank
                            if inplace and collective == "reduce-scatter"
                            else 0
                        )
                        self.assertEqual(
                            (rank.input_elements, rank.output_elements),
                            (inputs, outputs),
                        )
                        self.assertEqual(
                            (rank.send_offset_bytes, rank.receive_offset_bytes),
                            (send, receive),
                        )
                        self.assertEqual(
                            rank.allocation_bytes,
                            (max(inputs, outputs) * 2,)
                            if inplace
                            else (2 * inputs, 2 * outputs),
                        )
                        scratch = program.stats.scratch_chunks[rank.rank]
                        self.assertEqual(rank.scratch_bytes, scratch * 4)
                        self.assertEqual(
                            rank.registered_scratch_bytes,
                            scratch * 97 // program.stats.chunks_per_loop,
                        )
                        self.assertEqual(rank.written_input_chunks, ())

    def test_zero_allocation_fusion_and_large_low_latency_grid_tail(self):
        program = _program(
            "allgather",
            chunks=1,
            protocol="LL",
            inplace=True,
            compact=True,
            max_bytes=1 << 19,
        )
        launch = inspect_stock_launch(
            program, CatalogQuery("allgather", 3, 8_193, 4, inplace=True)
        )
        self.assertEqual(launch.elements_per_chunk, 8_193)
        self.assertEqual((launch.grid_iterations, launch.primitive_chunk_limit), (2, 1))
        self.assertEqual(
            tuple(row.send_offset_bytes for row in launch.by_rank), (0, 32_772, 65_544)
        )
        self.assertEqual(
            tuple((row.scratch_bytes, row.threadblocks) for row in launch.by_rank),
            ((0, 1),) * 3,
        )

    def test_explicit_mutable_input_reports_rank_local_offsets(self):
        program = read_commscheduler_xml(
            _document(_legacy_reduce_scatter()), allow_input_writes=True
        )
        query = CatalogQuery("reduce_scatter", 3, 5, 4)
        with self.assertRaisesRegex(ValueError, "writes to its separate input buffer"):
            inspect_stock_launch(program, query)
        result = inspect_stock_launch(program, replace(query, allow_input_writes=True))
        self.assertEqual(
            tuple(row.written_input_chunks for row in result.by_rank),
            ((0,), (1,), (2,)),
        )
        self.assertEqual(
            tuple(row.allocation_bytes for row in result.by_rank), ((60, 20),) * 3
        )

    def test_signed_total_bound_applies_to_native_selection_without_allocating(self):
        program = _program("allreduce", chunks=1, max_bytes=1 << 35)
        query = CatalogQuery("allreduce", 3, (1 << 31) - 1, 4)
        self.assertEqual(
            inspect_stock_launch(program, query).total_elements, query.count
        )
        with self.assertRaisesRegex(ValueError, "selector's signed integer range"):
            inspect_stock_launch(program, replace(query, count=1 << 31))
        gather = _program("allgather", 2, 1, max_bytes=1 << 35)
        with self.assertRaisesRegex(
            ValueError, "bytes exceed the selector's signed integer range"
        ):
            inspect_stock_launch(gather, CatalogQuery("allgather", 2, 1 << 28, 4))
        result = inspect_stock_launch(
            gather, CatalogQuery("allgather", 2, (1 << 28) - 1, 4)
        )
        self.assertEqual(result.selection_count, (1 << 31) - 8)
        exchange = _program("alltoall", 2, 1, max_bytes=1 << 35)
        selected = inspect_stock_launch(
            exchange, CatalogQuery("alltoall", 2, 1 << 30, 4)
        )
        self.assertEqual(
            (selected.selection_count, selected.selection_unit), (1 << 31, "elements")
        )

    def test_reserved_alltoall_name_requires_the_native_specialized_path(self):
        graph = Topology.preset("ring", 2)
        original = export_commscheduler_xml(compile_plan(graph, Request("alltoall", 1)))
        root = XML.fromstring(original)
        root.set("name", "2D")
        program = read_commscheduler_xml(_document(root))
        with self.assertRaisesRegex(
            ValueError, "2D AllToAll selects a different execution path"
        ):
            inspect_stock_launch(program, CatalogQuery("alltoall", 2, 1, 4))

    def test_query_requires_the_actual_protocol_collective_and_communicator(self):
        program = _program("allreduce", ranks=3)
        query = CatalogQuery("allreduce", 3, 4, 4)
        for candidate, message in (
            (replace(query, inplace=True), "layout does not match"),
            (replace(query, protocol="LL"), "protocol does not match"),
            (replace(query, ranks=2), "collective and rank count"),
            (replace(query, count=3), "do not divide evenly"),
            (
                replace(query, topology=Topology.preset("line", 3)),
                "required directed links",
            ),
        ):
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                inspect_stock_launch(program, candidate)
        with self.assertRaisesRegex(
            TypeError, "requires a RuntimeProgram and CatalogQuery"
        ):
            inspect_stock_launch(program, None)
        with self.assertRaisesRegex(ValueError, "require at least two ranks"):
            inspect_stock_launch(_program("allreduce", ranks=1), query)
        plan = compile_plan(Topology.preset("ring", 2), Request("broadcast", 1, root=0))
        custom = read_commscheduler_xml(export_commscheduler_xml(broadcast_as_custom_plan(plan)))
        with self.assertRaisesRegex(ValueError, "requires a stock collective"):
            inspect_stock_launch(custom, query)
