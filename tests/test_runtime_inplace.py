import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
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
    replay_runtime_program,
    validate_runtime_program,
)
from commscheduler.io import plan_document


def _causal_alias(protocol, *, ordered):
    root = _simple("allreduce", 1, [(1, 1, 0)] * 2, inplace=True)
    root.set("proto", protocol.value)
    _step(_block(root[0], send=1), "s", source=("i", 0), publish=int(ordered))
    _step(
        _block(root[0], recv=1),
        "r",
        target=("o", 0),
        wait=(0, 0) if ordered else (-1, -1),
    )
    _step(_block(root[1], send=0, recv=0), "rrcs", source=("i", 0), target=("o", 0))
    return _document(root)


class RuntimeInplaceTests(unittest.TestCase):
    def test_compact_ll_allreduce_uses_logical_stride_through_the_terminal_grid(self):
        plan = compile_plan(Topology.preset("ring", 2), Request("allreduce", 2))
        count = 2 * (RuntimeProtocol.LL.data_bytes_per_step // 8 + 2)
        document = export_commscheduler_xml(
            plan,
            protocol="LL",
            inplace=True,
            compact=True,
            max_scratch_slots=0,
            max_bytes=1 << 20,
        )
        runtime = read_commscheduler_xml(document)
        query = CatalogQuery(
            "allreduce", 2, count, 8, protocol="LL", inplace=True, dtype="int64"
        )
        inputs = (tuple(range(count)), tuple(100_000 + index for index in range(count)))
        result = replay_runtime_message(runtime, query, inputs)
        self.assertEqual(result.grid_iterations, 2)
        self.assertEqual(
            result.values, (tuple(100_000 + 2 * index for index in range(count)),) * 2
        )
        self.assertEqual(
            result.origins,
            (tuple((Slot(0, index), Slot(1, index)) for index in range(count)),) * 2,
        )

    def test_compact_allreduce_ring_has_no_scratch_for_each_protocol(self):
        plan = compile_plan(Topology.preset("ring", 4), Request("allreduce", 4))
        data = [[100 * rank + offset for offset in range(8)] for rank in range(4)]
        values = (tuple(600 + 4 * offset for offset in range(8)),) * 4
        origins = (
            tuple(
                tuple(Slot(rank, offset) for rank in range(4)) for offset in range(8)
            ),
        ) * 4
        for protocol in RuntimeProtocol:
            with self.subTest(protocol=protocol):
                document = export_commscheduler_xml(
                    plan,
                    inplace=True,
                    protocol=protocol,
                    compact=True,
                    max_scratch_slots=0,
                )
                runtime = read_commscheduler_xml(document)
                self.assertEqual(runtime.stats.threadblocks, (1,) * 4)
                self.assertEqual(runtime.stats.instructions, (7,) * 4)
                self.assertEqual(runtime.stats.scratch_chunks, (0,) * 4)
                query = CatalogQuery(
                    "allreduce", 4, 8, 4, inplace=True, protocol=protocol, dtype="int32"
                )
                checked = replay_runtime_message(runtime, query, data)
                self.assertEqual(checked.values, values)
                self.assertEqual(checked.origins, origins)

    def test_compact_allreduce_falls_back_if_an_output_would_alias_a_later_send(
        self,
    ):
        first, second = Slot(0, 0), Slot(1, 0)
        planned = Plan(
            Topology.preset("line", 2),
            Request("allreduce", 1),
            (
                (Transfer(first, Slot(1, 1)),),
                (Reduce((second, Slot(1, 1)), Slot(1, 2)),),
                (Transfer(second, Slot(0, 1)),),
                (Reduce((first, Slot(0, 1)), Slot(0, 2)),),
            ),
            ((2,), (2,)),
        )
        for protocol in RuntimeProtocol:
            with self.subTest(protocol=protocol):
                ordinary = export_commscheduler_xml(planned, inplace=True, protocol=protocol)
                self.assertEqual(
                    export_commscheduler_xml(
                        planned, inplace=True, protocol=protocol, compact=True
                    ),
                    ordinary,
                )
                checked = replay_runtime_program(read_commscheduler_xml(ordinary), [[11], [13]])
                self.assertEqual(checked.values, ((24,), (24,)))

    def test_simple_allreduce_waits_for_rank_local_access_before_alias_writes(self):
        plan = compile_plan(
            Topology.preset("complete", 3, capacity=2), Request("allreduce", 2)
        )
        document = export_commscheduler_xml(
            plan, inplace=True, compact=True, reuse_scratch=True
        )
        self.assertEqual(
            document, export_commscheduler_xml(plan, inplace=True, reuse_scratch=True)
        )
        root = XML.fromstring(document)
        for gpu in root:
            local = gpu.find("./tb[@send='-1'][@recv='-1']")
            for block in gpu:
                if block is not local:
                    self.assertTrue(
                        any(step.get("depid") == block.get("id") for step in local)
                    )
            self.assertEqual(
                sum(
                    int(step.get("cnt"))
                    for step in local.findall("step[@dstbuf='o']")
                    if int(step.get("dstoff")) >= 0
                ),
                2,
            )
        query = CatalogQuery("allreduce", 3, 4, 4, inplace=True, dtype="int32")
        program = read_commscheduler_xml(document)
        outputs = replay_runtime_message(
            program,
            query,
            [[300 * rank + index for index in range(4)] for rank in range(3)],
        )
        self.assertEqual(outputs.values, ((900, 903, 906, 909),) * 3)
        self.assertEqual(
            outputs.origins,
            (
                tuple(
                    tuple(Slot(rank, index) for rank in range(3)) for index in range(4)
                ),
            )
            * 3,
        )

    def test_low_latency_inplace_ring_fuses_with_native_fifo_credits(self):
        plan = compile_plan(Topology.preset("ring", 4), Request("allgather", 1))
        for protocol in (RuntimeProtocol.LL, RuntimeProtocol.LL128):
            with self.subTest(protocol=protocol):
                document = export_commscheduler_xml(
                    plan,
                    inplace=True,
                    protocol=protocol,
                    compact=True,
                    max_scratch_slots=0,
                )
                program = read_commscheduler_xml(document)
                self.assertEqual(program.stats.threadblocks, (1,) * 4)
                self.assertEqual(program.stats.instructions, (4,) * 4)
                self.assertEqual(program.stats.scratch_chunks, (0,) * 4)
                query = CatalogQuery(
                    "allgather", 4, 2, 4, inplace=True, protocol=protocol
                )
                rows = tuple((2 * rank, 2 * rank + 1) for rank in range(4))
                result = replay_runtime_message(program, query, rows, dtype="int32")
                self.assertEqual(result.values, (tuple(range(8)),) * 4)
                self.assertEqual(
                    result.origins,
                    (
                        tuple(
                            (Slot(rank, index),)
                            for rank in range(4)
                            for index in range(2)
                        ),
                    )
                    * 4,
                )

    def test_low_latency_direct_scatter_keeps_zero_scratch_and_peer_order(self):
        plan = compile_plan(
            Topology.preset("complete", 3, capacity=2), Request("reduce-scatter", 2)
        )
        rows = [[100 * source + offset for offset in range(12)] for source in range(3)]
        for protocol in (RuntimeProtocol.LL, RuntimeProtocol.LL128):
            with self.subTest(protocol=protocol):
                document = export_commscheduler_xml(
                    plan,
                    inplace=True,
                    protocol=protocol,
                    compact=True,
                    max_scratch_slots=0,
                )
                root = XML.fromstring(document)
                for gpu in root:
                    additions = gpu.findall(".//step[@type='rrc']")
                    self.assertEqual(
                        sum(int(step.get("depid")) >= 0 for step in additions), 2
                    )
                    self.assertEqual(
                        sum(int(step.get("hasdep")) for step in additions), 2
                    )
                program = read_commscheduler_xml(document)
                self.assertEqual(program.stats.scratch_chunks, (0,) * 3)
                self.assertEqual(program.stats.instructions, (8,) * 3)
                query = CatalogQuery(
                    "reduce_scatter", 3, 4, 4, inplace=True, protocol=protocol
                )
                origins = tuple(
                    tuple(
                        tuple(Slot(source, offset) for source in range(3))
                        for offset in range(4 * rank, 4 * (rank + 1))
                    )
                    for rank in range(3)
                )
                result = replay_runtime_message(program, query, rows, dtype="int32")
                self.assertEqual(result.origins, origins)
                self.assertEqual(
                    result.values,
                    tuple(
                        tuple(
                            300 + 3 * offset
                            for offset in range(4 * rank, 4 * (rank + 1))
                        )
                        for rank in range(3)
                    ),
                )

    def test_low_latency_allgather_keeps_local_shards_through_aligned_tail_slices(self):
        plan = compile_plan(
            Topology.preset("ring", 2, capacity=2), Request("allgather", 2)
        )
        for protocol, width in ((RuntimeProtocol.LL, 8194), (RuntimeProtocol.LL128, 3)):
            with self.subTest(protocol=protocol, width=width):
                count = width * 2
                document = export_commscheduler_xml(
                    plan,
                    protocol=protocol,
                    inplace=True,
                    batch=True,
                    max_scratch_slots=0,
                    max_bytes=1 << 20,
                )
                rows = (tuple(range(count)), tuple(range(-count, 0)))
                runtime = read_commscheduler_xml(document)
                checked = replay_runtime_message(
                    runtime,
                    CatalogQuery(
                        "allgather", 2, count, 4, inplace=True, protocol=protocol
                    ),
                    rows,
                    dtype="int32",
                )
                self.assertEqual(
                    checked.grid_iterations, 2 if protocol is RuntimeProtocol.LL else 1
                )
                self.assertEqual(checked.values, (rows[0] + rows[1],) * 2)
                self.assertEqual(
                    checked.origins,
                    (
                        tuple(
                            (Slot(rank, index),)
                            for rank in range(2)
                            for index in range(count)
                        ),
                    )
                    * 2,
                )

    def test_low_latency_reduce_scatter_writes_the_owned_alias_after_peer_reads(self):
        plan = compile_plan(
            Topology.preset("complete", 3, capacity=2), Request("reduce-scatter", 2)
        )
        data = [[100 * rank + index for index in range(12)] for rank in range(3)]
        for protocol in (RuntimeProtocol.LL, RuntimeProtocol.LL128):
            with self.subTest(protocol=protocol):
                document = export_commscheduler_xml(
                    plan,
                    protocol=protocol,
                    inplace=True,
                    batch=True,
                    channels=2,
                    reuse_scratch=True,
                )
                checked = replay_runtime_message(
                    read_commscheduler_xml(document),
                    CatalogQuery(
                        "reduce_scatter", 3, 4, 4, inplace=True, protocol=protocol
                    ),
                    data,
                    dtype="int32",
                )
                self.assertEqual(
                    checked.values,
                    tuple(
                        tuple(
                            300 + 3 * index for index in range(4 * rank, 4 * (rank + 1))
                        )
                        for rank in range(3)
                    ),
                )
                self.assertEqual(
                    checked.origins,
                    tuple(
                        tuple(
                            tuple(Slot(source, index) for source in range(3))
                            for index in range(4 * rank, 4 * (rank + 1))
                        )
                        for rank in range(3)
                    ),
                )

    def test_compact_inplace_scatter_accumulates_direct_peers_in_original_sum_order(
        self,
    ):
        plan = compile_plan(
            Topology.preset("complete", 3, capacity=2), Request("reduce-scatter", 2)
        )
        compact = export_commscheduler_xml(
            plan, inplace=True, compact=True, max_scratch_slots=0
        )
        root = XML.fromstring(compact)
        self.assertEqual(len(root.findall(".//step[@type='rrc']")), 12)
        self.assertTrue(
            all(
                step.get("srcbuf") == step.get("dstbuf") == "o"
                for step in root.findall(".//step[@type='rrc']")
            )
        )
        programs = [
            read_commscheduler_xml(document)
            for document in (compact, export_commscheduler_xml(plan, inplace=True))
        ]
        self.assertEqual(programs[0].stats.scratch_chunks, (0, 0, 0))
        self.assertEqual(programs[0].stats.threadblocks, (4, 4, 4))
        self.assertEqual(programs[0].stats.instructions, (8, 8, 8))
        supplied = [[1e8] * 6, [-1e8] * 6, [1.0] * 6]
        query = CatalogQuery("reduce_scatter", 3, 2, 4, inplace=True, dtype="float32")
        compact_result, ordinary_result = [
            replay_runtime_message(program, query, supplied) for program in programs
        ]
        self.assertEqual(compact_result.values, ordinary_result.values)
        self.assertEqual(compact_result.origins, ordinary_result.origins)
        self.assertEqual(compact_result.values, ((0.0, 0.0),) * 3)

        reordered = replace(
            plan,
            rounds=tuple(
                tuple(
                    replace(op, sources=(op.sources[0], *op.sources[:0:-1]))
                    if isinstance(op, Reduce)
                    else op
                    for op in round_
                )
                for round_ in plan.rounds
            ),
        )
        reversed_peers = read_commscheduler_xml(
            export_commscheduler_xml(reordered, inplace=True, compact=True, max_scratch_slots=0)
        )
        replay = replay_runtime_message(reversed_peers, query, supplied)
        self.assertEqual(replay.values, ((1.0, 1.0), (1.0, 1.0), (0.0, 0.0)))
        self.assertEqual(replay.origins, compact_result.origins)

    def test_compact_inplace_scatter_falls_back_for_relays_and_altered_reduction_order(
        self,
    ):
        tree = compile_plan(Topology.preset("line", 3), Request("reduce-scatter", 1))
        direct = compile_plan(
            Topology.preset("complete", 3), Request("reduce-scatter", 1)
        )
        changed = replace(
            direct,
            rounds=tuple(
                tuple(
                    replace(op, sources=op.sources[::-1])
                    if isinstance(op, Reduce)
                    else op
                    for op in round_
                )
                for round_ in direct.rounds
            ),
        )
        for plan in (tree, changed):
            with self.subTest(topology=plan.topology):
                self.assertEqual(
                    export_commscheduler_xml(plan, inplace=True, compact=True),
                    export_commscheduler_xml(plan, inplace=True),
                )

    def test_simple_inplace_reduce_scatter_publishes_the_owned_slice_after_peers_finish(
        self,
    ):
        plan = compile_plan(
            Topology.preset("complete", 3, capacity=2), Request("reduce-scatter", 2)
        )
        document = export_commscheduler_xml(
            plan, inplace=True, channels=2, compact=True, reuse_scratch=True
        )
        root = XML.fromstring(document)
        for gpu in root:
            peer_blocks = [
                block
                for block in gpu
                if block.get("recv") != "-1" or block.get("send") != "-1"
            ]
            block = gpu.find("./tb[@send='-1'][@recv='-1']")
            output_writes = [
                step
                for step in gpu.iter("step")
                if step.get("dstbuf") == "o" and int(step.get("dstoff")) >= 0
            ]
            self.assertEqual(sum(int(step.get("cnt")) for step in output_writes), 2)
            self.assertTrue(
                all(
                    step in list(block) and step.get("type") == "cpy"
                    for step in output_writes
                )
            )
            for peer in peer_blocks:
                self.assertTrue(
                    any(step.get("depid") == peer.get("id") for step in block)
                )
            self.assertFalse(
                any(
                    int(step.get("dstoff")) >= 0
                    for step in gpu.findall(".//step[@dstbuf='i']")
                )
            )

        senders = [[100 * rank + offset for offset in range(12)] for rank in range(3)]
        query = CatalogQuery("reduce_scatter", 3, 4, 4, inplace=True)
        runtime = read_commscheduler_xml(document)
        self.assertEqual(runtime.stats.input_chunks, (6, 6, 6))
        self.assertEqual(runtime.stats.output_chunks, (2, 2, 2))
        result = replay_runtime_message(runtime, query, senders, dtype="int32")
        self.assertEqual(
            result.values,
            tuple(
                tuple(300 + 3 * index for index in range(4 * rank, 4 * (rank + 1)))
                for rank in range(3)
            ),
        )
        self.assertEqual(
            result.origins,
            tuple(
                tuple(
                    tuple(Slot(source, index) for source in range(3))
                    for index in range(4 * rank, 4 * (rank + 1))
                )
                for rank in range(3)
            ),
        )

    def test_compact_inplace_allgather_fuses_the_ring_without_touching_its_input(self):
        plan = compile_plan(Topology.preset("ring", 4), Request("allgather", 1))
        ordinary = read_commscheduler_xml(export_commscheduler_xml(plan, inplace=True))
        compact = read_commscheduler_xml(export_commscheduler_xml(plan, inplace=True, compact=True))
        self.assertEqual(ordinary.stats.threadblocks, (2,) * 4)
        self.assertEqual(compact.stats.threadblocks, (1,) * 4)
        self.assertEqual(compact.stats.instructions, (4,) * 4)
        self.assertEqual(compact.stats.scratch_chunks, (0,) * 4)
        inputs = [[3], [5], [7], [11]]
        result = replay_runtime_program(compact, inputs)
        self.assertEqual(result, replay_runtime_program(ordinary, inputs))
        self.assertEqual(result.values, ((3, 5, 7, 11),) * 4)

    def test_simple_allgather_leaves_each_local_shard_in_aliased_output(self):
        plan = compile_plan(
            Topology.preset("line", 3, capacity=2), Request("allgather", 2)
        )
        document = export_commscheduler_xml(plan, inplace=True, channels=2, max_scratch_slots=0)
        root = XML.fromstring(document)
        self.assertEqual((root.get("inplace"), root.get("outofplace")), ("1", "0"))
        self.assertEqual(root.findall(".//step[@type='cpy']"), [])
        self.assertEqual([int(gpu.get("s_chunks")) for gpu in root], [0, 0, 0])
        for rank, gpu in enumerate(root):
            local = {rank * 2, rank * 2 + 1}
            for receive in gpu.findall(".//step[@type='r']"):
                self.assertEqual(receive.get("dstbuf"), "o")
                start = int(receive.get("dstoff"))
                self.assertTrue(
                    local.isdisjoint(range(start, start + int(receive.get("cnt"))))
                )
        inputs = [[100 * rank + index for index in range(4)] for rank in range(3)]
        result = replay_runtime_message(
            read_commscheduler_xml(document),
            CatalogQuery("allgather", 3, 4, 4, inplace=True),
            inputs,
        )
        self.assertEqual(
            result.values, (tuple(value for row in inputs for value in row),) * 3
        )
        self.assertEqual(
            result.origins,
            (tuple((Slot(rank, index),) for rank in range(3) for index in range(4)),)
            * 3,
        )

    def test_simple_allgather_orders_a_returned_chunk_before_replacing_owned_slot(self):
        plan = compile_plan(Topology.preset("line", 2), Request("allgather", 1))
        returned = Slot(0, max(plan.outputs[0]) + 1)
        plan = replace(
            plan,
            rounds=(*plan.rounds, (Transfer(Slot(1, plan.outputs[1][0]), returned),)),
            outputs=((returned.index, plan.outputs[0][1]), plan.outputs[1]),
        )
        document = export_commscheduler_xml(plan, inplace=True, channels=2)
        gpu = XML.fromstring(document).find("./gpu[@id='0']")
        self.assertEqual(int(gpu.get("s_chunks")), 1)
        finishes = gpu.findall(".//step[@type='cpy']")
        self.assertEqual(len(finishes), 1)
        self.assertEqual(
            (
                finishes[0].get("srcbuf"),
                finishes[0].get("dstbuf"),
                finishes[0].get("dstoff"),
            ),
            ("s", "o", "0"),
        )
        # Both prior peer threadblocks must publish before the aliased copy.
        local = gpu.find("./tb[@send='-1'][@recv='-1']")
        self.assertEqual(
            sum(int(step.get("depid")) >= 0 for step in local.findall("step")), 2
        )
        result = replay_runtime_program(read_commscheduler_xml(document), [[13], [19]])
        self.assertEqual(result.values, ((13, 19), (13, 19)))
        self.assertEqual(result.origins, (((Slot(0, 0),), (Slot(1, 0),)),) * 2)
        compact_requested = export_commscheduler_xml(plan, inplace=True, compact=True)
        self.assertEqual(
            replay_runtime_program(read_commscheduler_xml(compact_requested), [[13], [19]]),
            result,
        )

    def test_multichannel_export_stages_values_and_orders_all_alias_writes(self):
        plan = compile_plan(
            Topology.preset("complete", 3, capacity=2), Request("allreduce", 3)
        )
        inputs = [[rank * 80 + chunk for chunk in range(9)] for rank in range(3)]
        for protocol in (RuntimeProtocol.LL, RuntimeProtocol.LL128):
            with self.subTest(protocol=protocol):
                document = export_commscheduler_xml(
                    plan,
                    protocol=protocol,
                    channels=2,
                    inplace=True,
                    reuse_scratch=True,
                )
                root = XML.fromstring(document)
                self.assertEqual(
                    (root.get("inplace"), root.get("outofplace")), ("1", "0")
                )
                for gpu in root:
                    output_copies = [
                        step
                        for step in gpu.iter("step")
                        if step.get("dstoff") != "-1" and step.get("dstbuf") == "o"
                    ]
                    self.assertEqual(
                        [step.get("type") for step in output_copies], ["cpy"] * 3
                    )
                    self.assertTrue(
                        all(step.get("srcbuf") == "s" for step in output_copies)
                    )
                    self.assertGreaterEqual(
                        sum(step.get("type") == "nop" for step in gpu.iter("step")), 2
                    )
                query = CatalogQuery(
                    "allreduce", 3, 9, 4, protocol=protocol, inplace=True
                )
                original_inputs = [row.copy() for row in inputs]
                result = replay_runtime_message(read_commscheduler_xml(document), query, inputs)
                self.assertEqual(
                    result.values, (tuple(240 + 3 * index for index in range(9)),) * 3
                )
                self.assertEqual(
                    result.origins,
                    (
                        tuple(
                            tuple(Slot(rank, offset) for rank in range(3))
                            for offset in range(9)
                        ),
                    )
                    * 3,
                )
                self.assertEqual(inputs, original_inputs)

    def test_alias_checks_need_local_order_even_with_a_peer_round_trip(self):
        for protocol in (RuntimeProtocol.LL, RuntimeProtocol.LL128):
            with self.subTest(protocol=protocol):
                inputs = [[11], [17]]
                unsafe = read_commscheduler_xml(_causal_alias(protocol, ordered=False))
                self.assertEqual(
                    replay_runtime_program(
                        replace(unsafe, _alias_dependencies=None), inputs
                    ).values,
                    ((28,), (28,)),
                )
                with self.assertRaisesRegex(
                    ValueError,
                    "writes a buffer chunk without ordering its prior accesses",
                ):
                    validate_runtime_program(unsafe)
                with self.assertRaisesRegex(
                    ValueError,
                    "writes a buffer chunk without ordering its prior accesses",
                ):
                    replay_runtime_message(
                        unsafe, CatalogQuery("allreduce", 2, 1, 8, inplace=True), inputs
                    )
                good = read_commscheduler_xml(_causal_alias(protocol, ordered=True))
                result = replay_runtime_program(good, inputs)
                self.assertEqual(result.values, ((28,), (28,)))
                self.assertEqual(result.origins, (((Slot(0, 0), Slot(1, 0)),),) * 2)

    def test_declared_alias_layout_partitions_catalog_and_multi_grid_replay(self):
        plan = compile_plan(Topology.preset("line", 2), Request("allreduce", 2))
        batched = {"protocol": RuntimeProtocol.LL, "max_bytes": 512 * 1024}
        good = _entry(export_commscheduler_xml(plan, inplace=True, **batched), "alias")
        other = _entry(export_commscheduler_xml(plan, **batched), "separate")
        catalog = RuntimeCatalog((good, other))
        chunk = 8199
        count = 2 * chunk
        inputs = [list(range(count)), list(range(70_000, 70_000 + count))]
        alias = CatalogQuery("allreduce", 2, count, 8, inplace=True)
        separate = CatalogQuery("allreduce", 2, count, 8, inplace=False)
        self.assertIs(catalog.select(alias), good)
        self.assertIs(catalog.select(separate), other)
        with self.assertRaisesRegex(ValueError, "layout does not match"):
            replay_runtime_message(good.program, separate, inputs)
        first = replay_runtime_message(catalog, alias, inputs)
        second = replay_runtime_message(catalog, separate, inputs)
        self.assertEqual(first.grid_iterations, 3)
        self.assertEqual((first.values, first.origins), (second.values, second.origins))
        self.assertEqual(
            first.values, (tuple(70_000 + 2 * index for index in range(count)),) * 2
        )
        for origins in first.origins:
            self.assertTrue(
                all(
                    cell == (Slot(0, index), Slot(1, index))
                    for index, cell in enumerate(origins)
                )
            )

    def test_rejects_invalid_modes_and_overlapping_local_reduction(self):
        source = Topology.preset("line", 2)
        plan = compile_plan(source, Request("allreduce", 1))
        with self.assertRaisesRegex(ValueError, "inplace must be a boolean"):
            export_commscheduler_xml(plan, protocol="LL", inplace=1)
        with self.assertRaisesRegex(ValueError, "in-place XML export requires"):
            export_commscheduler_xml(compile_plan(source, Request("alltoall", 1)), inplace=True)
        with self.assertRaisesRegex(ValueError, "in-place XML export requires"):
            export_commscheduler_xml(
                compile_plan(source, Request("alltoall", 1)),
                protocol="LL128",
                inplace=True,
            )
        too_many = export_commscheduler_xml(plan, protocol="LL", inplace=True)
        blocks = XML.fromstring(too_many)
        step = blocks.find(".//step[@type='re']")
        step.set("srcbuf", "i")
        step.set("srcoff", "0")
        step.set("dstbuf", "o")
        step.set("dstoff", "0")
        with self.assertRaisesRegex(ValueError, "overlapping input and output ranges"):
            read_commscheduler_xml(_document(blocks))

    def test_cli_export_and_replay_use_same_alias_contract(self):
        root = Path(__file__).resolve().parents[1]
        plan = compile_plan(Topology.preset("line", 2), Request("allreduce", 1))
        environment = [sys.executable, "-m", "commscheduler"]
        formatted = subprocess.check_output(
            [
                *environment,
                "export",
                "-",
                "--format",
                "commscheduler-xml",
                "--protocol",
                "LL",
                "--inplace",
            ],
            cwd=root,
            text=True,
            input=json.dumps(plan_document(plan)),
        )
        with tempfile.TemporaryDirectory() as directory:
            fixture = Path(directory) / "alias.xml"
            fixture.write_text(formatted)
            inspected = subprocess.check_output(
                [*environment, "check-xml", str(fixture)], cwd=root, text=True
            )
            replay = subprocess.check_output(
                [
                    *environment,
                    "replay-message",
                    "allreduce",
                    "--xml",
                    str(fixture),
                    "--ranks",
                    "2",
                    "--count",
                    "3",
                    "--element-bytes",
                    "8",
                    "--inplace",
                    "--protocol",
                    "LL",
                    "--inputs",
                    "-",
                ],
                cwd=root,
                text=True,
                input="[[1,3,5],[2,4,6]]",
            )
        self.assertTrue(json.loads(inspected)["inplace"])
        self.assertEqual(json.loads(replay)["values"], [[3, 7, 11]] * 2)


if __name__ == "__main__":
    unittest.main()
