import json
import unittest
from pathlib import Path
from xml.etree import ElementTree as XML

import commscheduler
from commscheduler import (
    CustomRequest,
    Request,
    Slot,
    Topology,
    compile_plan,
    compile_program,
    export_commscheduler_xml,
    read_program,
    replay_plan,
)
from commscheduler.check import _expected
from commscheduler.io import read_topology
from commscheduler.runtime_reader import (
    MAX_XML_BYTES,
    read_commscheduler_xml,
    replay_runtime_program,
    validate_runtime_program,
)

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _ring():
    topology = read_topology(
        json.loads((_EXAMPLES / "ring-shared-topology.json").read_text())
    )
    program = read_program(json.loads((_EXAMPLES / "ring-program.json").read_text()))
    return compile_program(topology, program)


def _document(root):
    return XML.tostring(root, encoding="unicode")


def _simple(collective, chunks, layouts, inplace=False):
    root = XML.Element(
        "algo",
        name="fixture",
        proto="Simple",
        nchannels="1",
        ngpus=str(len(layouts)),
        nchunksperloop=str(chunks),
        coll=collective,
        inplace=str(int(inplace)),
    )
    for rank, (inputs, outputs, scratch) in enumerate(layouts):
        XML.SubElement(
            root,
            "gpu",
            id=str(rank),
            i_chunks=str(inputs),
            o_chunks=str(outputs),
            s_chunks=str(scratch),
        )
    return root


def _block(gpu, send=-1, recv=-1):
    return XML.SubElement(
        gpu, "tb", id=str(len(gpu)), send=str(send), recv=str(recv), chan="0"
    )


def _step(
    block, kind, source=("i", -1), target=("o", -1), count=1, wait=(-1, -1), publish=0
):
    return XML.SubElement(
        block,
        "step",
        s=str(len(block)),
        type=kind,
        cnt=str(count),
        srcbuf=source[0],
        srcoff=str(source[1]),
        dstbuf=target[0],
        dstoff=str(target[1]),
        depid=str(wait[0]),
        deps=str(wait[1]),
        hasdep=str(publish),
    )


class RuntimeReaderTests(unittest.TestCase):
    def test_public_xml_replay_uses_the_checked_execution_entry_point(self):
        self.assertIs(commscheduler.replay_runtime_program, replay_runtime_program)

    def test_empty_local_threadblocks_keep_native_ids_and_have_no_replay_steps(self):
        root = _simple("custom", 1, [(1, 1, 0), (0, 1, 0)])
        _block(root[0])
        copy = _block(root[0])
        _step(copy, "cpy", source=("i", 0), target=("o", 0), publish=1)
        sender = _block(root[0], send=1)
        send = _step(sender, "s", source=("o", 0), wait=(1, 0))
        receiver = _block(root[1], recv=0)
        _step(receiver, "r", target=("o", 0))
        spare = _block(root[1])

        request = CustomRequest((1, 0), (((Slot(0, 0),),),) * 2)
        program = read_commscheduler_xml(_document(root))
        stats = validate_runtime_program(program, request=request)
        self.assertEqual(stats.threadblocks, (3, 2))
        self.assertEqual(stats.instructions, (2, 1))
        self.assertEqual(stats.traffic, ((0, 0, 1, 1),))
        result = replay_runtime_program(program, ((17,), ()), request=request)
        self.assertEqual(result.values, ((17,), (17,)))
        self.assertEqual(result.origins, (((Slot(0, 0),),),) * 2)

        send.set("depid", "0")
        with self.assertRaisesRegex(ValueError, "publishing step"):
            read_commscheduler_xml(_document(root))
        send.set("depid", "1")
        spare.set("recv", "0")
        with self.assertRaisesRegex(
            ValueError, "empty runtime XML threadblock cannot declare a peer"
        ):
            read_commscheduler_xml(_document(root))

    def test_accepts_native_distributed_names_beyond_the_display_limit(self):
        plan = compile_plan(Topology.preset("line", 2), Request("alltoall", 1))
        root = XML.fromstring(export_commscheduler_xml(plan))
        name = "Alltoall(n=4)-DistributedHubAndSpoke(local=two-device,copies=2,bw=2)-steps=2"
        root.set("name", name)
        program = read_commscheduler_xml(_document(root))
        self.assertEqual(validate_runtime_program(program).name, name)
        self.assertEqual(
            replay_runtime_program(program, [[1, 2], [3, 4]]).values, ((1, 3), (2, 4))
        )

    def test_name_attribute_limit_counts_utf8_bytes(self):
        plan = compile_plan(Topology.preset("line", 2), Request("allgather", 1))
        root = XML.fromstring(export_commscheduler_xml(plan))
        maximum = "é" * 127 + "x"
        root.set("name", maximum)
        self.assertEqual(read_commscheduler_xml(_document(root)).stats.name, maximum)
        root.set("name", maximum + "x")
        with self.assertRaisesRegex(ValueError, "255 printable UTF-8 bytes"):
            read_commscheduler_xml(_document(root))

    def assert_matches_plan(self, plan, inputs, **export_options):
        program = read_commscheduler_xml(export_commscheduler_xml(plan, **export_options))
        request = plan.request if isinstance(plan.request, CustomRequest) else None
        stats = validate_runtime_program(program, request=request)
        self.assertEqual(stats.ranks, plan.topology.ranks)
        actual = replay_runtime_program(program, inputs, request=request)
        self.assertEqual(actual.values, replay_plan(plan, inputs).values)
        expected = tuple(
            tuple(
                tuple(sorted(_expected(plan, rank, offset).elements()))
                for offset in range(len(row))
            )
            for rank, row in enumerate(plan.outputs)
        )
        self.assertEqual(actual.origins, expected)
        return stats

    def test_generated_default_and_compact_ring_have_the_same_origins(self):
        plan = _ring()
        inputs = ((2, 13, 41), (3, 17, 43), (5, 19, 47))
        default = self.assert_matches_plan(plan, inputs)
        compact = self.assert_matches_plan(plan, inputs, compact=True)
        self.assertEqual(default.instructions, (12, 12, 12))
        self.assertEqual(compact.instructions, (5, 5, 5))
        self.assertFalse(compact.inplace)
        self.assertEqual(compact.scratch_chunks, (0, 0, 0))
        self.assertEqual(default.traffic, ((0, 0, 1, 4), (0, 1, 2, 4), (0, 2, 0, 4)))
        self.assertEqual(compact.traffic, default.traffic)

        alias = XML.fromstring(export_commscheduler_xml(plan, compact=True))
        alias.set("inplace", "1")
        alias.attrib.pop("outofplace")
        for gpu in alias:
            gpu.set("o_chunks", "0")
        for step in alias.findall(".//step"):
            if step.get("type") in ("r", "rcs", "rrcs"):
                step.set("dstbuf", "i")
        result = replay_runtime_program(read_commscheduler_xml(_document(alias)), inputs)
        self.assertEqual(result.values, ((10, 49, 131),) * 3)
        self.assertEqual(result.origins[0][1], (Slot(0, 1), Slot(1, 1), Slot(2, 1)))

    def test_alias_offsets_for_inplace_gather_and_scatter(self):
        gathered = _simple("allgather", 2, [(1, 2, 0)] * 2, inplace=True)
        scattered = _simple("reduce_scatter", 2, [(2, 1, 0)] * 2, inplace=True)
        for rank, peer in ((0, 1), (1, 0)):
            block = _block(gathered[rank], peer, peer)
            _step(block, "s", source=("o", rank))
            _step(block, "r", target=("o", peer))
            block = _block(scattered[rank], peer, peer)
            _step(block, "s", source=("i", peer))
            _step(block, "rrc", source=("i", rank), target=("o", 0))
        result = replay_runtime_program(
            read_commscheduler_xml(_document(gathered)), ((7,), (-4,))
        )
        self.assertEqual(result.values, ((7, -4), (7, -4)))
        self.assertEqual(result.origins[1], ((Slot(0, 0),), (Slot(1, 0),)))
        result = replay_runtime_program(
            read_commscheduler_xml(_document(scattered)), ((7, 11), (-4, 19))
        )
        self.assertEqual(result.values, ((3,), (30,)))
        self.assertEqual(result.origins[1], ((Slot(0, 1), Slot(1, 1)),))

    def test_supported_collectives_and_batched_multichannel_traffic(self):
        for collective in ("allgather", "alltoall", "allreduce", "reduce-scatter"):
            with self.subTest(collective=collective):
                request = Request(collective, 2)
                plan = compile_plan(Topology.preset("complete", 3, capacity=4), request)
                inputs = tuple(
                    tuple(10 * rank + i for i in range(request.input_count(3, rank)))
                    for rank in range(3)
                )
                stats = self.assert_matches_plan(plan, inputs, channels=2)
                self.assertEqual(stats.channels, 2)
        plan = compile_plan(
            Topology.preset("ring", 2, capacity=73), Request("allgather", 73)
        )
        stats = self.assert_matches_plan(
            plan, (tuple(range(73)), tuple(range(73, 146)))
        )
        self.assertEqual(stats.traffic, ((0, 0, 1, 73), (0, 1, 0, 73)))

    def test_custom_requires_matching_contract_and_applies_nop_chains(self):
        expected = tuple(Slot(rank, 0) for rank in range(4))
        request = CustomRequest((1,) * 4, ((), (), (), (expected,)))
        inputs = ((1,), (2,), (3,), (4,))
        plan = compile_plan(Topology.preset("complete", 4), request)
        xml = export_commscheduler_xml(plan)
        self.assertGreaterEqual(xml.count('type="nop"'), 2)
        self.assert_matches_plan(plan, inputs)
        program = read_commscheduler_xml(xml)
        with self.assertRaisesRegex(ValueError, "requires a CustomRequest"):
            validate_runtime_program(program)
        with self.assertRaisesRegex(ValueError, "does not match.*buffer layout"):
            validate_runtime_program(
                program,
                request=CustomRequest((1,) * 4, (((expected[0],),), (), (), ())),
            )
        different = CustomRequest((1,) * 4, ((), (), (), ((expected[:-1]),)))
        with self.assertRaisesRegex(ValueError, "incorrect collective provenance"):
            replay_runtime_program(program, inputs, request=different)

    def test_xml_syntax_and_resource_limits_are_strict(self):
        baseline = export_commscheduler_xml(_ring(), compact=True)
        prefixed = ("<?xml version='1.0' encoding='UTF-8'?>" + baseline).encode()
        self.assertEqual(read_commscheduler_xml(prefixed).stats.ranks, 3)
        cases = (
            ("<!DOCTYPE algo>" + baseline, "directives"),
            ("<?xml-stylesheet?>" + baseline, "declaration"),
            ("<?xml version='1.0' encoding='latin1'?>" + baseline, "declaration"),
            (b"\xff" + baseline.encode(), "UTF-8"),
            (b" " * (MAX_XML_BYTES + 1), "exceeds .* bytes"),
            ("é" * (MAX_XML_BYTES // 2 + 1), "exceeds .* bytes"),
            (
                baseline.replace('proto="Simple"', 'proto="LL64"'),
                "must be Simple, LL, or LL128",
            ),
            (
                baseline.replace('coll="allreduce"', 'coll="broadcast"'),
                "unsupported.*collective",
            ),
            (
                baseline.replace('outofplace="1"', 'outofplace="0"'),
                "flags are ambiguous",
            ),
            (
                baseline.replace('maxBytes="134217728"', 'nthreads="128"'),
                "unknown.*nthreads",
            ),
            (baseline.replace('nchannels="1"', 'nchannels="abc"'), "decimal integer"),
            (baseline.replace('dstoff="1"', 'dstoff="400"'), "declared bounds"),
            (baseline.replace('type="rrcs"', 'type="cuda"'), "unsupported.*opcode"),
            (
                baseline.replace("</algo>", "<x><x><x><x/></x></x></x></algo>"),
                "depth or node limit",
            ),
            (baseline.replace("</algo>", ""), "invalid runtime XML"),
        )
        for document, diagnostic in cases:
            with (
                self.subTest(diagnostic=diagnostic),
                self.assertRaisesRegex(ValueError, diagnostic),
            ):
                read_commscheduler_xml(document)

    def test_rejects_fifo_count_mismatch_multiple_owners_and_credit_cycle(self):
        plan = compile_plan(
            Topology.preset("ring", 2, capacity=2), Request("allgather", 2)
        )
        root = XML.fromstring(export_commscheduler_xml(plan))
        root.find(".//step[@type='r']").set("cnt", "1")
        with self.assertRaisesRegex(ValueError, "FIFO instruction counts do not pair"):
            read_commscheduler_xml(_document(root))

        root = XML.fromstring(export_commscheduler_xml(plan))
        _step(_block(root[0], send=1), "s", source=("i", 0))
        with self.assertRaisesRegex(ValueError, "ambiguous peer FIFO ownership"):
            read_commscheduler_xml(_document(root))

        root = _simple("alltoall", 6, [(6, 6, 0)] * 2)
        for rank, peer in ((0, 1), (1, 0)):
            block = _block(root[rank], peer, peer)
            for index in range(3):
                _step(block, "s", source=("i", 3 * peer + index))
            for index in range(3):
                _step(block, "r", target=("o", 3 * peer + index))
        with self.assertRaisesRegex(ValueError, "bounded peer FIFO cycle"):
            read_commscheduler_xml(_document(root))

    def test_rejects_bad_dependencies_uninitialized_reads_and_buffer_races(self):
        root = _simple("allreduce", 1, [(1, 1, 1)])
        _step(_block(root[0]), "cpy", ("s", 0), ("o", 0))
        with self.assertRaisesRegex(ValueError, "uninitialized buffer"):
            validate_runtime_program(read_commscheduler_xml(_document(root)))
        first = root.find(".//step")
        first.set("srcbuf", "i")
        _step(_block(root[0]), "cpy", ("i", 0), ("o", 0))
        with self.assertRaisesRegex(ValueError, "ordering its prior accesses"):
            validate_runtime_program(read_commscheduler_xml(_document(root)))
        second = root[0][1][0]
        second.set("depid", "0")
        second.set("deps", "0")
        with self.assertRaisesRegex(ValueError, "publishing step"):
            read_commscheduler_xml(_document(root))
        first.set("hasdep", "1")
        self.assertEqual(
            replay_runtime_program(read_commscheduler_xml(_document(root)), ((6,),)).values,
            ((6,),),
        )

    def test_reader_requires_a_writer_dependency_when_scratch_is_initialized_elsewhere(
        self,
    ):
        root = _simple("allreduce", 1, [(1, 1, 1)])
        producer = _step(_block(root[0]), "cpy", ("i", 0), ("s", 0), publish=1)
        consumer = _step(_block(root[0]), "cpy", ("s", 0), ("o", 0))
        with self.assertRaisesRegex(ValueError, "without ordering its writer"):
            validate_runtime_program(read_commscheduler_xml(_document(root)))
        consumer.set("depid", "0")
        with self.assertRaisesRegex(ValueError, "needs both a block and a step"):
            read_commscheduler_xml(_document(root))
        consumer.set("deps", "0")
        self.assertEqual(
            replay_runtime_program(read_commscheduler_xml(_document(root)), ((23,),)).values,
            ((23,),),
        )
        producer.set("dstbuf", "i")
        with self.assertRaisesRegex(ValueError, "may not write its input"):
            read_commscheduler_xml(_document(root))

    def test_reader_rejects_ambiguous_reduction_fusion_and_unapplied_nops(self):
        root = _simple("allreduce", 4, [(4, 4, 2)])
        reduction = _block(root[0])
        _step(reduction, "re", ("i", 0), ("s", 0))
        _step(reduction, "re", ("i", 1), ("s", 0), count=2)
        with self.assertRaisesRegex(
            ValueError, "adjacent reductions have ambiguous counts"
        ):
            read_commscheduler_xml(_document(root))

        root = _simple("allreduce", 1, [(1, 1, 0)])
        _step(_block(root[0]), "cpy", ("i", 0), ("o", 0), publish=1)
        _step(_block(root[0]), "nop", count=0, wait=(0, 0))
        with self.assertRaisesRegex(ValueError, "unapplied nop dependency"):
            read_commscheduler_xml(_document(root))

        compact = XML.fromstring(export_commscheduler_xml(_ring(), compact=True))
        compact.find(".//step[@type='rrcs']").set("cnt", "2")
        with self.assertRaisesRegex(ValueError, "fused .* require a single chunk"):
            read_commscheduler_xml(_document(compact))

    def test_symbolic_provenance_rejects_equal_numeric_values_from_wrong_slots(self):
        root = _simple("allreduce", 2, [(2, 2, 2)])
        block = _block(root[0])
        _step(block, "cpy", ("i", 1), ("o", 0))
        _step(block, "cpy", ("i", 0), ("o", 1))
        program = read_commscheduler_xml(_document(root))
        with self.assertRaisesRegex(ValueError, "incorrect collective provenance"):
            replay_runtime_program(program, ((5, 5),))

        block[0].set("srcoff", "0")
        block[1].set("srcoff", "1")
        _step(block, "cpy", ("i", 0), ("s", 0))
        _step(block, "re", ("s", 0), ("o", 0))
        with self.assertRaisesRegex(ValueError, "original input more than once"):
            validate_runtime_program(read_commscheduler_xml(_document(root)))

    def test_numeric_inputs_are_checked_before_execution(self):
        program = read_commscheduler_xml(export_commscheduler_xml(_ring()))
        for inputs, diagnostic in (
            (None, "requires numeric inputs"),
            ((), "one numeric input array"),
            (((), (), ()), "requires 3 runtime input values"),
            (((True, 1, 2), (1, 2, 3), (1, 2, 3)), "only finite numbers"),
            (((float("nan"), 1, 2), (1, 2, 3), (1, 2, 3)), "only finite numbers"),
        ):
            with (
                self.subTest(diagnostic=diagnostic),
                self.assertRaisesRegex(ValueError, diagnostic),
            ):
                replay_runtime_program(program, inputs)
