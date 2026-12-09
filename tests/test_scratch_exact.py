import sys
import unittest
from importlib.util import find_spec
from itertools import combinations, product
from unittest.mock import patch

from commscheduler import (
    Request,
    ScratchAllocationError,
    Topology,
    compile_plan,
    export_commscheduler_xml,
)
from commscheduler.exact import _exact_deadline, _ExactUnproved
from commscheduler.scratch import _exact_offsets, _greedy_offsets, _Lifetime, _verify_placement


def _lifetimes(widths, predecessors):
    return tuple(
        _Lifetime(index, width, 1 << index, sum(1 << node for node in preceding))
        for index, (width, preceding) in enumerate(
            zip(widths, predecessors, strict=True)
        )
    )


def _enumerate_placements(widths, predecessors, extent):
    """Enumerate consecutive ranges using independent sets of occupied slots."""
    conflicts = [
        (left, right)
        for left, right in combinations(range(len(widths)), 2)
        if left not in predecessors[right]
    ]
    possible_offsets = [range(extent - width + 1) for width in widths]
    for offsets in product(*possible_offsets):
        occupied = [
            set(range(start, start + width))
            for start, width in zip(offsets, widths, strict=True)
        ]
        if all(occupied[left].isdisjoint(occupied[right]) for left, right in conflicts):
            return offsets
    return None


class ExactScratchBoundaryTests(unittest.TestCase):
    def test_empty_and_trivially_minimal_layout_work_without_solver(self):
        plan = compile_plan(Topology.preset("complete", 1), Request("allreduce", 2))
        regions = _lifetimes((3, 2), (set(), {0}))
        with patch.dict(sys.modules, {"z3": None}):
            self.assertEqual(
                export_commscheduler_xml(plan, exact_scratch=True, max_scratch_slots=0),
                export_commscheduler_xml(plan),
            )
            self.assertEqual(
                _exact_offsets(regions, 3, _exact_deadline(2000)), ((0, 0), 3)
            )

    def test_dependency_failure_is_distinguished_from_infeasibility(self):
        regions = _lifetimes((3, 1, 2), (set(), {0}, {0}))
        with patch.dict(sys.modules, {"z3": None}):
            with self.assertRaisesRegex(
                ScratchAllocationError, "install commscheduler-planner"
            ) as error:
                _exact_offsets(regions, 3, _exact_deadline(2000))
            self.assertEqual(error.exception.reason, "dependency")
            with self.assertRaisesRegex(
                ScratchAllocationError, "proven bound of 3"
            ) as error:
                _exact_offsets(regions, 2, _exact_deadline(2000))
            self.assertEqual(error.exception.reason, "infeasible")

    def test_expired_deadline_and_model_limit_leave_the_bound_unproved(self):
        regions = _lifetimes((3, 1, 2), (set(), {0}, {0}))
        with self.assertRaisesRegex(ScratchAllocationError, "timed out") as error:
            _exact_offsets(regions, 3, 0)
        self.assertEqual(error.exception.reason, "timeout")
        with (
            patch("commscheduler.scratch._MAX_MODEL_TERMS", 2),
            self.assertRaisesRegex(ScratchAllocationError, "model size limit") as error,
        ):
            _exact_offsets(regions, 3, _exact_deadline(2000))
        self.assertEqual(error.exception.reason, "model-limit")

    def test_independent_offset_check_rejects_bounds_and_interference(self):
        regions = _lifetimes((2, 2), (set(), set()))
        with self.assertRaisesRegex(RuntimeError, "out-of-bounds"):
            _verify_placement(regions, (0, 1), 2)
        with self.assertRaisesRegex(RuntimeError, "interfering"):
            _verify_placement(regions, (0, 1), 3)

    def test_validates_mode_and_solver_budget(self):
        plan = compile_plan(Topology.preset("complete", 1), Request("allreduce", 2))
        for kwargs, diagnostic in (
            ({"exact_scratch": 1}, "must be a boolean"),
            ({"scratch_timeout_ms": 10}, "requires exact_scratch"),
            ({"exact_scratch": True, "scratch_timeout_ms": 0}, "timeout_ms must be"),
        ):
            with (
                self.subTest(kwargs=kwargs),
                self.assertRaisesRegex(ValueError, diagnostic),
            ):
                export_commscheduler_xml(plan, **kwargs)


class UniformScratchTests(unittest.TestCase):
    def test_chain_cover_matches_exhaustive_offsets_for_four_lifetime_dags(self):
        widths = (2, 2, 2, 2)
        pairs = tuple(combinations(range(4), 2))
        with patch.dict(sys.modules, {"z3": None}):
            for edges in product((False, True), repeat=len(pairs)):
                before = [set() for _ in widths]
                for (source, target), selected in zip(pairs, edges, strict=True):
                    if selected:
                        before[target].add(source)
                        before[target].update(before[source])
                regions = _lifetimes(widths, before)
                expected = next(
                    size
                    for size in range(2, 9)
                    if _enumerate_placements(widths, before, size) is not None
                )
                with self.subTest(predecessors=before):
                    self.assertEqual(
                        _exact_offsets(regions, None, _exact_deadline(2000))[1],
                        expected,
                    )

    def test_large_disjoint_groups_need_an_augmenting_path_each(self):
        groups = 150
        predecessors = tuple(
            before
            for index in range(0, 4 * groups, 4)
            for before in (set(), set(), {index, index + 1}, {index})
        )
        regions = _lifetimes((2,) * (4 * groups), predecessors)
        self.assertEqual(_greedy_offsets(regions)[1], 6 * groups)
        with patch.dict(sys.modules, {"z3": None}):
            _, extent = _exact_offsets(regions, 4 * groups, _exact_deadline(2000))
            self.assertEqual(extent, 4 * groups)
            with self.assertRaisesRegex(
                ScratchAllocationError, "proven bound of 600"
            ) as error:
                _exact_offsets(regions, 4 * groups - 1, _exact_deadline(2000))
            self.assertEqual(error.exception.reason, "infeasible")


@unittest.skipUnless(find_spec("z3"), "exact scratch allocation requires z3-solver")
class ExactScratchSolverTests(unittest.TestCase):
    def test_placement_matches_exhaustive_bound_for_weighted_partial_orders(self):
        fixtures = (
            ((1, 1, 1, 1), (set(), set(), {0, 1}, {0}), 2),
            ((3, 1, 2), (set(), {0}, {0}), 3),
            ((2, 2, 1, 1, 2), (set(), set(), {0}, {0, 1}, {0, 2}), 4),
            ((3, 1, 3, 2, 1, 3, 3), (set(), {0}, set(), {0, 1}, {2}, {0}, {2}), 9),
        )
        for widths, predecessors, expected in fixtures:
            with self.subTest(widths=widths, predecessors=predecessors):
                regions = _lifetimes(widths, predecessors)
                self.assertIsNone(
                    _enumerate_placements(widths, predecessors, expected - 1)
                )
                self.assertIsNotNone(
                    _enumerate_placements(widths, predecessors, expected)
                )
                offsets, extent = _exact_offsets(
                    regions, expected, _exact_deadline(2000)
                )
                self.assertEqual(extent, expected)
                self.assertEqual(
                    max(start + width for start, width in zip(offsets, widths)), extent
                )
                self.assertEqual(
                    _exact_offsets(regions, None, _exact_deadline(2000))[1], extent
                )
                with self.assertRaises(ScratchAllocationError) as error:
                    _exact_offsets(regions, expected - 1, _exact_deadline(2000))
                self.assertEqual(error.exception.reason, "infeasible")

    def test_reuses_disjoint_subranges_of_a_retired_lifetime(self):
        regions = _lifetimes((3, 1, 2), (set(), {0}, {0}))
        self.assertEqual(_greedy_offsets(regions)[1], 5)
        offsets, extent = _exact_offsets(regions, 3, _exact_deadline(2000))
        self.assertEqual((offsets[0], extent), (0, 3))
        self.assertEqual(
            set(range(offsets[2], offsets[2] + 2)) | {offsets[1]}, {0, 1, 2}
        )

    def test_solver_unknown_is_reported_without_infeasibility_or_greedy_fallback(self):
        regions = _lifetimes((3, 1, 2), (set(), {0}, {0}))
        with (
            patch(
                "commscheduler.scratch._ScratchEncoding.witness",
                side_effect=_ExactUnproved("solver-unknown", "injected interruption"),
            ),
            self.assertRaisesRegex(
                ScratchAllocationError, "before establishing a minimum"
            ) as error,
        ):
            _exact_offsets(regions, 3, _exact_deadline(2000))
        self.assertEqual(error.exception.reason, "solver-unknown")
