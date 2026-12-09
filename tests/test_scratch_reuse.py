import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from xml.etree import ElementTree as XML

from commscheduler import (
    CustomRequest,
    Plan,
    RankGroup,
    Reduce,
    Request,
    ScratchAllocationError,
    Slot,
    Topology,
    Transfer,
    compile_hierarchical_plan,
    compile_plan,
    compile_program,
    export_commscheduler_xml,
    read_commscheduler_xml,
    read_program,
    replay_plan,
    replay_runtime_program,
    validate_runtime_program,
    verify_runtime_replay,
)
from commscheduler.catalog import CatalogQuery
from commscheduler.io import read_topology
from commscheduler.message import replay_runtime_message

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _ring_compact_source():
    topology = read_topology(
        json.loads((_EXAMPLES / "ring-shared-topology.json").read_text())
    )
    program = read_program(json.loads((_EXAMPLES / "ring-program.json").read_text()))
    return compile_program(topology, program)


def _signature_without_scratch_addresses(document):
    root = XML.fromstring(document)
    for gpu in root:
        gpu.attrib.pop("s_chunks")
        for step in gpu.findall("./tb/step"):
            for prefix in ("src", "dst"):
                if step.get(f"{prefix}buf") == "s":
                    step.attrib.pop(f"{prefix}off")
    return XML.tostring(root)


class ScratchReuseTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("z3"), "exact scratch allocation requires z3-solver")
    def test_exact_scratch_fits_a_tighter_batched_reduce_scatter_budget(self):
        plan = compile_plan(
            Topology.preset("line", 4, capacity=2), Request("reduce-scatter", 3)
        )
        options = {"channels": 2, "protocol": "LL128", "batch": True}
        original = export_commscheduler_xml(plan, **options)
        greedy = export_commscheduler_xml(plan, reuse_scratch=True, **options)
        exact = export_commscheduler_xml(
            plan, exact_scratch=True, max_scratch_slots=18, **options
        )
        expected = {
            original: (3, 24, 24, 3),
            greedy: (3, 19, 17, 3),
            exact: (3, 18, 17, 3),
        }
        inputs = [[rank * 73 - index * 7 for index in range(24)] for rank in range(4)]
        for xml, sizes in expected.items():
            with self.subTest(scratch=sizes):
                self.assertEqual(
                    _signature_without_scratch_addresses(xml),
                    _signature_without_scratch_addresses(original),
                )
                program = read_commscheduler_xml(xml)
                self.assertEqual(program.stats.scratch_chunks, sizes)
                result = verify_runtime_replay(
                    plan, program, inputs, elements_per_chunk=2, dtype="int32"
                )
                values = tuple(
                    tuple(
                        sum(row[offset] for row in inputs)
                        for offset in range(rank * 6, (rank + 1) * 6)
                    )
                    for rank in range(4)
                )
                self.assertEqual(result.runtime.values, values)

        with self.assertRaisesRegex(ValueError, "rank 1 needs 19"):
            export_commscheduler_xml(plan, reuse_scratch=True, max_scratch_slots=18, **options)
        with self.assertRaisesRegex(
            ScratchAllocationError, "rank 1.*proven bound of 18"
        ) as error:
            export_commscheduler_xml(plan, exact_scratch=True, max_scratch_slots=17, **options)
        self.assertEqual(error.exception.reason, "infeasible")

    def test_batched_multichannel_reuses_scratch_without_changing_communication_or_waits(
        self,
    ):
        topology = Topology.preset("line", 4, capacity=2)
        plan = compile_plan(topology, Request("reduce-scatter", 3))
        original = export_commscheduler_xml(plan, channels=2)
        optimized = export_commscheduler_xml(plan, channels=2, reuse_scratch=True)
        base = read_commscheduler_xml(original)
        reuse = read_commscheduler_xml(optimized)
        self.assertEqual(base.stats.scratch_chunks, (3, 24, 24, 3))
        self.assertEqual(reuse.stats.scratch_chunks, (3, 19, 17, 3))
        self.assertEqual(reuse.stats.channels, 2)
        self.assertEqual(reuse.stats.traffic, base.stats.traffic)
        self.assertIn('cnt="2"', optimized)
        self.assertEqual(
            _signature_without_scratch_addresses(original),
            _signature_without_scratch_addresses(optimized),
        )

        inputs = [[rank * 41 + index for index in range(12)] for rank in range(4)]
        result = replay_runtime_program(reuse, inputs)
        self.assertEqual(result.values, replay_plan(plan, inputs).values)
        self.assertEqual(result, replay_runtime_program(base, inputs))
        query = CatalogQuery("reduce-scatter", 4, 6, 4)
        message = [[rank * 83 + index for index in range(24)] for rank in range(4)]
        self.assertEqual(
            replay_runtime_message(reuse, query, message),
            replay_runtime_message(base, query, message),
        )
        self.assertEqual(
            optimized, export_commscheduler_xml(plan, channels=2, reuse_scratch=True)
        )

    def test_reuses_custom_local_reduction_lifetimes_with_the_same_contract(self):
        topology = Topology.preset("line", 2)
        initial = tuple(Slot(0, index) for index in range(4))
        first, second, third, fourth = initial
        temporary_first, result_first, temporary_second, result_second = (
            Slot(0, index) for index in range(4, 8)
        )
        request = CustomRequest(
            (4, 0),
            (((first, second, third), (first, third, fourth), (third,), (fourth,)), ()),
        )
        rounds = (
            (Reduce((first, second), temporary_first),),
            (Reduce((temporary_first, third), result_first),),
            (Reduce((third, fourth), temporary_second),),
            (Reduce((temporary_second, first), result_second),),
        )
        plan = Plan(
            topology,
            request,
            rounds,
            ((result_first.index, result_second.index, 2, 3), ()),
        )
        original = read_commscheduler_xml(export_commscheduler_xml(plan))
        optimized = read_commscheduler_xml(
            export_commscheduler_xml(plan, reuse_scratch=True, max_scratch_slots=1)
        )
        self.assertEqual(original.stats.scratch_chunks, (2, 0))
        self.assertEqual(optimized.stats.scratch_chunks, (1, 0))
        self.assertEqual(
            replay_runtime_program(
                optimized, [[3, 5, 7, 11], []], request=request
            ).values,
            ((15, 21, 7, 11), ()),
        )
        query = CatalogQuery("custom", 2, 8, 4, request=request)
        operands = [[3, 30, 5, 50, 7, 70, 11, 110], []]
        self.assertEqual(
            replay_runtime_message(optimized, query, operands),
            replay_runtime_message(original, query, operands),
        )

    def test_abstract_round_order_does_not_establish_scratch_hazards_across_blocks(
        self,
    ):
        topology = Topology.preset("line", 3)
        left, right = Slot(0, 0), Slot(2, 0)
        request = CustomRequest((1, 0, 1), (((right,),), (), ((left,),)))
        through_left, through_right = Slot(1, 0), Slot(1, 1)
        output_left, output_right = Slot(0, 1), Slot(2, 1)
        rounds = (
            (Transfer(left, through_left),),
            (Transfer(through_left, output_right),),
            (Transfer(right, through_right),),
            (Transfer(through_right, output_left),),
        )
        plan = Plan(topology, request, rounds, ((1,), (), (1,)))
        optimized = export_commscheduler_xml(plan, channels=2, reuse_scratch=True)
        parsed = read_commscheduler_xml(optimized)
        self.assertEqual(parsed.stats.scratch_chunks, (0, 2, 0))
        self.assertEqual(
            replay_runtime_program(parsed, [[13], [], [21]], request=request).values,
            ((21,), (), (13,)),
        )

        unsafe = XML.fromstring(optimized)
        relay = unsafe[1]
        relay.set("s_chunks", "1")
        for step in relay.findall("./tb/step"):
            for role in ("src", "dst"):
                if step.get(f"{role}buf") == "s":
                    step.set(f"{role}off", "0")
        with self.assertRaisesRegex(ValueError, "without ordering"):
            validate_runtime_program(
                read_commscheduler_xml(XML.tostring(unsafe)), request=request
            )

    def test_hierarchical_reduce_scatter_reduces_peak_allocation_with_a_strict_budget(
        self,
    ):
        topology = Topology.preset("complete", 4)
        groups = (RankGroup(0, (0, 1)), RankGroup(2, (2, 3)))
        plan = compile_hierarchical_plan(topology, Request("reduce-scatter", 4), groups)
        self.assertEqual(
            read_commscheduler_xml(export_commscheduler_xml(plan, channels=2)).stats.scratch_chunks,
            (44, 0, 44, 0),
        )
        reused = export_commscheduler_xml(
            plan, channels=2, reuse_scratch=True, max_scratch_slots=25
        )
        self.assertEqual(read_commscheduler_xml(reused).stats.scratch_chunks, (25, 0, 25, 0))
        with self.assertRaisesRegex(
            ValueError, "rank 0 needs 25 CommScheduler XML scratch slots"
        ):
            export_commscheduler_xml(plan, channels=2, reuse_scratch=True, max_scratch_slots=24)
        with self.assertRaisesRegex(
            ValueError, "rank 0 needs 44 CommScheduler XML scratch slots"
        ):
            export_commscheduler_xml(plan, channels=2, max_scratch_slots=25)

    def test_compact_zero_scratch_keeps_its_layout_and_multichannel_can_fall_back(self):
        plan = _ring_compact_source()
        compact = export_commscheduler_xml(plan, compact=True)
        self.assertEqual(
            compact,
            export_commscheduler_xml(
                plan, compact=True, reuse_scratch=True, max_scratch_slots=0
            ),
        )
        program = read_commscheduler_xml(compact)
        self.assertEqual(program.stats.scratch_chunks, (0, 0, 0))
        self.assertFalse(program.stats.inplace)

        fallback = compile_plan(
            Topology.preset("ring", 4), Request("reduce-scatter", 3)
        )
        reused = export_commscheduler_xml(fallback, channels=2, reuse_scratch=True)
        self.assertEqual(
            reused,
            export_commscheduler_xml(fallback, channels=2, reuse_scratch=True, compact=True),
        )

    def test_default_bytes_and_flag_validation(self):
        plan = compile_plan(Topology.preset("ring", 4), Request("reduce-scatter", 3))
        self.assertEqual(
            export_commscheduler_xml(plan), export_commscheduler_xml(plan, reuse_scratch=False)
        )
        with self.assertRaisesRegex(ValueError, "reuse_scratch must be a boolean"):
            export_commscheduler_xml(plan, reuse_scratch=1)
        for limit in (-1, True, 32769):
            with (
                self.subTest(limit=limit),
                self.assertRaisesRegex(
                    ValueError, "max_scratch_slots must be an integer"
                ),
            ):
                export_commscheduler_xml(plan, max_scratch_slots=limit)

    def test_empty_blocks_with_no_scratch_remain_exportable(self):
        plan = compile_plan(Topology.preset("complete", 1), Request("allreduce", 2))
        xml = export_commscheduler_xml(plan, reuse_scratch=True, max_scratch_slots=0)
        self.assertEqual(xml, export_commscheduler_xml(plan))
        self.assertEqual(read_commscheduler_xml(xml).stats.scratch_chunks, (0,))
