import unittest
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as XML

from test_runtime_reader import _block, _simple, _step

import commscheduler
from commscheduler import (
    CustomRequest,
    Link,
    Request,
    Slot,
    Topology,
    compile_plan,
    export_commscheduler_xml,
    read_commscheduler_xml,
)
from commscheduler.catalog import CatalogQuery, load_runtime_catalog
from commscheduler.message import replay_runtime_message
from commscheduler.runtime_reader import _execute_chunks

_CATALOG = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "runtime-catalog"
    / "catalog.json"
)


def _program(kind, ranks, chunks, *, topology=None, maximum=128):
    topology = Topology.preset("complete", ranks) if topology is None else topology
    return read_commscheduler_xml(
        export_commscheduler_xml(
            compile_plan(topology, Request(kind, chunks)),
            max_bytes=maximum,
        )
    )


def _reference_origins(kind, ranks, count):
    rows = []
    for rank in range(ranks):
        origins = []
        size = ranks * count if kind in {"allgather", "alltoall"} else count
        for index in range(size):
            if kind == "allgather":
                slots = (Slot(*divmod(index, count)),)
            elif kind == "alltoall":
                sender, offset = divmod(index, count)
                slots = (Slot(sender, rank * count + offset),)
            else:
                offset = rank * count + index if kind == "reduce-scatter" else index
                slots = tuple(Slot(sender, offset) for sender in range(ranks))
            origins.append(slots)
        rows.append(tuple(origins))
    return tuple(rows)


class MessageReplayTests(unittest.TestCase):
    def test_aligned_message_replay_uses_the_public_execution_entry_point(self):
        self.assertIs(commscheduler.replay_runtime_message, replay_runtime_message)

    def test_four_rank_message_values_and_origins_for_all_supported_stock_collectives(
        self,
    ):
        ranks, count = 4, 6
        for kind in ("allgather", "alltoall", "allreduce", "reduce-scatter"):
            with self.subTest(collective=kind):
                rank_extents = (
                    count * ranks if kind in {"alltoall", "reduce-scatter"} else count
                )
                inputs = [
                    [rank * 100 + index for index in range(rank_extents)]
                    for rank in range(ranks)
                ]
                program = _program(kind, ranks, 2)
                query = CatalogQuery(kind, ranks, count, 4)
                expected_origins = _reference_origins(kind, ranks, count)
                expected = tuple(
                    tuple(
                        sum(inputs[slot.rank][slot.index] for slot in cell)
                        for cell in row
                    )
                    for row in expected_origins
                )
                result = replay_runtime_message(program, query, inputs)
                self.assertEqual(result.values, expected)
                self.assertEqual(result.origins, expected_origins)
                self.assertEqual(result.elements_per_chunk, 3)
                self.assertEqual(
                    result.message_bytes, 24 if kind == "allreduce" else 96
                )
                self.assertEqual(result.program_name, program.stats.name)
                self.assertIsNone(result.catalog_id)

    def test_catalog_uses_message_shape_to_select_an_aligned_program(self):
        catalog = load_runtime_catalog(_CATALOG)
        for count, expected, width in ((8, "wide", 4), (9, "basic", 9)):
            with self.subTest(count=count):
                inputs = [list(range(count)), list(range(100, 100 + count))]
                result = replay_runtime_message(
                    catalog,
                    CatalogQuery("allreduce", 2, count, 4),
                    inputs,
                )
                self.assertEqual(result.catalog_id, expected)
                self.assertEqual(result.elements_per_chunk, width)
                self.assertEqual(result.values, (tuple(map(sum, zip(*inputs))),) * 2)
        with self.assertRaisesRegex(ValueError, "no catalog program is compatible"):
            replay_runtime_message(
                catalog, CatalogQuery("allreduce", 2, 16, 4), [[], []]
            )

    def test_inplace_alias_offsets_remap_contiguous_chunks_without_mutating_inputs(
        self,
    ):
        gathered = _simple("allgather", 2, [(1, 2, 0)] * 2, inplace=True)
        scattered = _simple("reduce_scatter", 2, [(2, 1, 0)] * 2, inplace=True)
        for rank, peer in ((0, 1), (1, 0)):
            block = _block(gathered[rank], peer, peer)
            _step(block, "s", source=("o", rank))
            _step(block, "r", target=("o", peer))
            block = _block(scattered[rank], peer, peer)
            _step(block, "s", source=("i", peer))
            _step(block, "rrc", source=("i", rank), target=("o", 0))
        for kind, xml, inputs, expected in (
            (
                "allgather",
                gathered,
                [[2, 3, 5], [7, 11, 13]],
                ((2, 3, 5, 7, 11, 13),) * 2,
            ),
            (
                "reduce-scatter",
                scattered,
                [[2, 3, 5, 7, 11, 13], [17, 19, 23, 29, 31, 37]],
                ((19, 22, 28), (36, 42, 50)),
            ),
        ):
            with self.subTest(collective=kind):
                saved = [row.copy() for row in inputs]
                program = read_commscheduler_xml(XML.tostring(xml))
                result = replay_runtime_message(
                    program, CatalogQuery(kind, 2, 3, 4, inplace=True), inputs
                )
                self.assertEqual(result.values, expected)
                self.assertEqual(result.origins, _reference_origins(kind, 2, 3))
                self.assertEqual(inputs, saved)

        single = read_commscheduler_xml(
            XML.tostring(_simple("allreduce", 1, [(1, 1, 0)], inplace=True))
        )
        result = replay_runtime_message(
            single, CatalogQuery("allreduce", 1, 2, 4, inplace=True), [[11, 13]]
        )
        self.assertEqual(result.values, ((11, 13),))
        self.assertEqual(result.origins, (((Slot(0, 0),), (Slot(0, 1),)),))

    def test_custom_ragged_rank_rows_map_each_contiguous_block_to_original_indices(
        self,
    ):
        topology = Topology.preset("line", 2)
        request = CustomRequest((2, 0), ((), ((Slot(0, 1),), (Slot(0, 0),))))
        program = read_commscheduler_xml(export_commscheduler_xml(compile_plan(topology, request)))
        query = CatalogQuery("custom", 2, 6, 4, request=request)
        result = replay_runtime_message(program, query, [[2, 3, 5, 7, 11, 13], []])
        self.assertEqual(result.values, ((), (7, 11, 13, 2, 3, 5)))
        self.assertEqual(
            result.origins,
            ((), tuple((Slot(0, index),) for index in (3, 4, 5, 0, 1, 2))),
        )

        wrong = CustomRequest((2, 0), ((), ((Slot(0, 0),), (Slot(0, 1),))))
        with self.assertRaisesRegex(ValueError, "incorrect collective provenance"):
            replay_runtime_message(
                program,
                CatalogQuery("custom", 2, 6, 4, request=wrong),
                [[2, 3, 5, 7, 11, 13], []],
            )

    def test_reduces_lanes_in_original_order_and_checks_structure_once(self):
        topology = Topology.preset("line", 3)
        program = _program("allreduce", 3, 1, topology=topology)
        inputs = [[1e16, 3.0], [-1e16, 1e16], [1.0, -1e16]]
        with patch("commscheduler.message._execute_chunks", wraps=_execute_chunks) as execute:
            result = replay_runtime_message(
                program, CatalogQuery("allreduce", 3, 2, 8), inputs
            )
        execute.assert_called_once()
        self.assertEqual(result.values, ((0.0, 3.0),) * 3)
        self.assertEqual(result.origins, _reference_origins("allreduce", 3, 2))

        two = _program("allreduce", 2, 1)
        not_cast = replay_runtime_message(
            two, CatalogQuery("allreduce", 2, 1, 1), [[1000], [2400]]
        )
        self.assertEqual(not_cast.values, ((3400,),) * 2)
        with self.assertRaisesRegex(
            ValueError, "numeric reduction produced a non-finite value"
        ):
            replay_runtime_message(
                two, CatalogQuery("allreduce", 2, 2, 8), [[1e308, 1], [1e308, 2]]
            )

    def test_checks_query_layout_window_alignment_and_links_before_replay(self):
        program = _program("allgather", 4, 2)
        with self.assertRaisesRegex(ValueError, "collective and rank count"):
            replay_runtime_message(program, CatalogQuery("allgather", 3, 4, 4), [])
        with self.assertRaisesRegex(ValueError, "layout does not match"):
            replay_runtime_message(
                program, CatalogQuery("allgather", 4, 4, 4, inplace=True), []
            )
        with self.assertRaisesRegex(ValueError, "outside the runtime XML byte window"):
            replay_runtime_message(program, CatalogQuery("allgather", 4, 8, 4), [])
        with self.assertRaisesRegex(ValueError, "do not divide evenly"):
            replay_runtime_message(program, CatalogQuery("allgather", 4, 3, 4), [])

        narrow = _program("allreduce", 2, 1)
        topology = Topology(2, (Link(0, 1),))
        with self.assertRaisesRegex(
            ValueError, "required directed links are missing: 1->0"
        ):
            replay_runtime_message(
                narrow, CatalogQuery("allreduce", 2, 2, 4, topology=topology), []
            )
        inplace = read_commscheduler_xml(
            XML.tostring(_simple("alltoall", 1, [(1, 1, 0)], inplace=True))
        )
        with self.assertRaisesRegex(ValueError, "in-place alltoall is unavailable"):
            replay_runtime_message(
                inplace, CatalogQuery("alltoall", 1, 1, 4, inplace=True), [[1]]
            )

    def test_rejects_extent_errors_nonfinite_inputs_and_invalid_runtime_program(self):
        program = _program("allreduce", 2, 1)
        query = CatalogQuery("allreduce", 2, 2, 4)
        with self.assertRaisesRegex(
            ValueError, "message replay requires a CatalogQuery"
        ):
            replay_runtime_message(program, None, [])
        with self.assertRaisesRegex(
            ValueError, "requires a RuntimeProgram or RuntimeCatalog"
        ):
            replay_runtime_message("xml", query, [])
        with self.assertRaisesRegex(
            ValueError, "requires one numeric input array per rank"
        ):
            replay_runtime_message(program, query, [[11, 13]])
        with self.assertRaisesRegex(
            ValueError, "rank 1 requires 2 runtime input values"
        ):
            replay_runtime_message(program, query, [[11, 13], [17]])
        with self.assertRaisesRegex(
            ValueError, "runtime inputs must contain only finite numbers"
        ):
            replay_runtime_message(program, query, [[11, 13], [17, float("inf")]])
        with self.assertRaisesRegex(ValueError, "exceeds the budget of 1 work items"):
            replay_runtime_message(program, query, None, max_work_items=1)
        with self.assertRaisesRegex(
            ValueError, "message work item budget must be an integer"
        ):
            replay_runtime_message(program, query, [], max_work_items=True)
        unwritten = read_commscheduler_xml(
            XML.tostring(_simple("allreduce", 1, [(1, 1, 0)] * 2))
        )
        with self.assertRaisesRegex(
            ValueError, "rank 0 runtime output 0 is uninitialized"
        ):
            replay_runtime_message(unwritten, query, [[1, 2], [3, 4]])
