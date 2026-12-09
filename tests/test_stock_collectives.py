import json
import unittest
from importlib.util import find_spec
from pathlib import Path

from commscheduler import (
    CapacityGroup,
    Link,
    Slot,
    Topology,
    compile_plan,
    export_commscheduler_xml,
    read_commscheduler_xml,
    replay_plan,
    replay_runtime_program,
    validate,
)
from commscheduler.collectives import StockCollective, stock_request
from commscheduler.io import (
    custom_collective_document,
    plan_document,
    read_custom_collective,
    read_plan,
)


def _inputs(request):
    return tuple(
        tuple(100 * rank + index + 1 for index in range(count))
        for rank, count in enumerate(request.input_counts)
    )


def _result(inputs, request):
    return tuple(
        tuple(sum(inputs[slot.rank][slot.index] for slot in origins) for origins in row)
        for row in request.output_sources
    )


class StockCollectiveLayoutTests(unittest.TestCase):
    def test_rooted_collectives_preserve_rank_major_chunks(self):
        topology = Topology.preset("line", 4)
        gather = stock_request("gather", 4, 2, root=3)
        scatter = stock_request("scatter", 4, 2, root=3)
        reduce = stock_request("reduce", 4, 2, root=3)
        self.assertEqual(gather.input_counts, (2, 2, 2, 2))
        self.assertEqual(scatter.input_counts, (0, 0, 0, 8))
        self.assertEqual(
            gather.output_sources[3],
            tuple((Slot(source, chunk),) for source in range(4) for chunk in range(2)),
        )
        self.assertEqual(scatter.output_sources[1], ((Slot(3, 2),), (Slot(3, 3),)))
        self.assertEqual(
            reduce.output_sources[3][1], tuple(Slot(rank, 1) for rank in range(4))
        )
        self.assertEqual(
            replay_plan(compile_plan(topology, gather), _inputs(gather)).values,
            ((), (), (), (1, 2, 101, 102, 201, 202, 301, 302)),
        )
        self.assertEqual(
            replay_plan(compile_plan(topology, scatter), _inputs(scatter)).values,
            ((301, 302), (303, 304), (305, 306), (307, 308)),
        )
        self.assertEqual(
            replay_plan(compile_plan(topology, reduce), _inputs(reduce)).values,
            ((), (), (), (604, 608)),
        )

    def test_scan_uses_inclusive_rank_prefix_with_only_forward_links(self):
        topology = Topology(4, tuple(Link(rank, rank + 1) for rank in range(3)))
        request = stock_request("scan", 4, 2)
        self.assertEqual(
            request.output_sources[2],
            (
                (Slot(0, 0), Slot(1, 0), Slot(2, 0)),
                (Slot(0, 1), Slot(1, 1), Slot(2, 1)),
            ),
        )
        self.assertEqual(
            replay_plan(compile_plan(topology, request), _inputs(request)).values,
            ((1, 2), (102, 104), (303, 306), (604, 608)),
        )

    def test_multiroot_occurrences_are_separate_ordered_lanes(self):
        roots = (2, 0, 2)
        broadcast = stock_request("multiroot-broadcast", 3, 2, roots=roots)
        gather = stock_request("multiroot-gather", 3, 2, roots=roots)
        scatter = stock_request("multiroot-scatter", 3, 2, roots=roots)
        self.assertEqual(broadcast.input_counts, (2, 0, 4))
        self.assertEqual(
            broadcast.output_sources[1],
            tuple(
                (slot,)
                for slot in (
                    Slot(2, 0),
                    Slot(2, 1),
                    Slot(0, 0),
                    Slot(0, 1),
                    Slot(2, 2),
                    Slot(2, 3),
                )
            ),
        )
        self.assertEqual(gather.input_counts, (6, 6, 6))
        self.assertEqual(tuple(map(len, gather.output_sources)), (6, 0, 12))
        self.assertEqual(
            gather.output_sources[2][:4],
            ((Slot(0, 0),), (Slot(0, 1),), (Slot(0, 4),), (Slot(0, 5),)),
        )
        self.assertEqual(scatter.input_counts, (6, 0, 12))
        self.assertEqual(
            scatter.output_sources[2],
            tuple(
                (slot,)
                for slot in (
                    Slot(2, 8),
                    Slot(2, 9),
                    Slot(0, 4),
                    Slot(0, 5),
                    Slot(2, 10),
                    Slot(2, 11),
                )
            ),
        )
        topology = Topology.preset("complete", 3)
        for request in (broadcast, gather, scatter):
            with self.subTest(request=request):
                plan = compile_plan(topology, request, routing="compare")
                self.assertEqual(
                    replay_plan(plan, _inputs(request)).values,
                    _result(_inputs(request), request),
                )
                self.assertEqual(read_plan(plan_document(plan)), plan)
                self.assertEqual(
                    read_custom_collective(custom_collective_document(request)), request
                )

    def test_single_rank_and_example_documents_are_valid(self):
        for kind in StockCollective:
            options = (
                {"roots": (0, 0)}
                if kind.value.startswith("multiroot-")
                else {"root": 0}
                if kind is not StockCollective.SCAN
                else {}
            )
            with self.subTest(kind=kind):
                request = stock_request(kind, 1, 2, **options)
                plan = compile_plan(Topology(1, ()), request)
                self.assertEqual(plan.rounds, ())
                self.assertEqual(
                    replay_plan(plan, _inputs(request)).values, _inputs(request)
                )
        example = (
            Path(__file__).resolve().parents[1]
            / "examples"
            / "multiroot-gather-collective.json"
        )
        self.assertEqual(
            read_custom_collective(json.loads(example.read_text())),
            stock_request("multiroot-gather", 3, roots=[2, 0, 2]),
        )

    def test_invalid_sizes_and_root_selections_fail_before_materializing_outputs(self):
        cases = (
            ("allgather", 3, 1, {}, "unsupported stock collective"),
            ("scan", 0, 1, {}, "rank count"),
            ("scan", True, 1, {}, "rank count"),
            ("scan", 3, False, {}, "chunk count"),
            ("scan", 3, 1, {"root": 0}, "without a root selection"),
            ("scan", 3, 1, {"roots": [0]}, "without a root selection"),
            ("reduce", 3, 1, {}, "requires one root"),
            ("gather", 3, 1, {"root": 0, "roots": [0]}, "requires one root"),
            ("scatter", 3, 1, {"root": True}, "root rank must be an integer"),
            ("scatter", 3, 1, {"root": 3}, "outside the 3-rank collective"),
            ("multiroot-broadcast", 3, 1, {"roots": "012"}, "ordered sequence"),
            ("multiroot-scatter", 3, 1, {"roots": {0, 1}}, "ordered sequence"),
            ("multiroot-gather", 3, 1, {"roots": []}, "nonempty"),
            (
                "multiroot-gather",
                3,
                1,
                {"roots": [1, -1]},
                "root rank must be an integer",
            ),
            ("multiroot-gather", 3, 1, {"root": 0, "roots": [1]}, "ordered sequence"),
            ("scan", 1000, 1, {}, "layout exceeds"),
            ("gather", 3, 100_000, {"root": 0}, "layout exceeds"),
            (
                "multiroot-broadcast",
                3,
                1,
                {"roots": range(1_000_000)},
                "layout exceeds",
            ),
            (
                "multiroot-broadcast",
                3,
                1,
                {"roots": range(10**30)},
                "layout exceeds",
            ),
        )
        for kind, ranks, chunks, options, diagnostic in cases:
            with (
                self.subTest(kind=kind, diagnostic=diagnostic),
                self.assertRaisesRegex(ValueError, diagnostic),
            ):
                stock_request(kind, ranks, chunks, **options)

    def test_xml_replay_supports_uniform_custom_layouts(self):
        topology = Topology.preset("complete", 3)
        for kind, options in (
            ("reduce", {"root": 2}),
            ("scan", {}),
            ("multiroot-broadcast", {"roots": (2, 2)}),
            ("multiroot-gather", {"roots": (2, 0, 1)}),
            ("multiroot-scatter", {"roots": (2, 0, 1)}),
        ):
            with self.subTest(kind=kind):
                request = stock_request(kind, 3, 2, **options)
                plan = compile_plan(topology, request)
                replay = replay_runtime_program(
                    read_commscheduler_xml(export_commscheduler_xml(plan)),
                    _inputs(request),
                    request=request,
                )
                self.assertEqual(replay.values, _result(_inputs(request), request))
                self.assertEqual(replay.origins, request.output_sources)

        for request in (
            stock_request("gather", 3, root=1),
            stock_request("scatter", 3, root=1),
            stock_request("multiroot-broadcast", 3, roots=(2, 0)),
        ):
            with (
                self.subTest(request=request),
                self.assertRaisesRegex(ValueError, "common chunk count"),
            ):
                export_commscheduler_xml(compile_plan(topology, request))


@unittest.skipUnless(find_spec("z3"), "z3-solver is an optional dependency")
class StockCollectiveExactTests(unittest.TestCase):
    def test_bounded_exact_paths_keep_stock_order_and_provenance(self):
        topology = Topology.preset("complete", 3)
        for kind, options, horizon in (
            ("gather", {"root": 2}, 1),
            ("scatter", {"root": 2}, 1),
            ("reduce", {"root": 2}, 2),
            ("scan", {}, 2),
            ("multiroot-broadcast", {"roots": (2, 0)}, 1),
            ("multiroot-gather", {"roots": (2, 0, 1)}, 1),
            ("multiroot-scatter", {"roots": (2, 0, 1)}, 1),
        ):
            with self.subTest(kind=kind):
                request = stock_request(kind, 3, **options)
                plan = compile_plan(
                    topology,
                    request,
                    routing="exact",
                    max_rounds=horizon,
                    timeout_ms=2000,
                )
                self.assertEqual(validate(plan).rounds, horizon)
                self.assertEqual(
                    replay_plan(plan, _inputs(request)).values,
                    _result(_inputs(request), request),
                )

    def test_exact_rooted_reduce_honors_shared_ingress_capacity(self):
        edges = ((0, 2), (1, 2))
        topology = Topology(
            3,
            tuple(Link(*edge) for edge in edges),
            (CapacityGroup("root-port", 1, edges),),
        )
        request = stock_request("reduce", 3, root=2)
        with self.assertRaisesRegex(ValueError, "unsatisfiable"):
            compile_plan(
                topology, request, routing="exact", max_rounds=2, timeout_ms=2000
            )
        plan = compile_plan(
            topology, request, routing="exact", max_rounds=3, timeout_ms=2000
        )
        self.assertEqual(validate(plan).capacity_group_peaks, (("root-port", 1),))
        replay = replay_runtime_program(
            read_commscheduler_xml(export_commscheduler_xml(plan)),
            _inputs(request),
            request=request,
        )
        self.assertEqual(replay.values, ((), (), (303,)))
        self.assertEqual(replay.origins[2], ((Slot(0, 0), Slot(1, 0), Slot(2, 0)),))
