# Licensed under the MIT License.

import unittest
from importlib.util import find_spec
from unittest.mock import patch

from commscheduler import exact
from commscheduler.model import (
    CapacityGroup,
    CustomRequest,
    Link,
    Request,
    Slot,
    Topology,
    Transfer,
)
from commscheduler.performance import (
    GroupPerformance,
    LinkPerformance,
    PerformanceProfile,
    ReductionPerformance,
)
from commscheduler.planner import compile_plan
from commscheduler.replay import replay_plan
from commscheduler.robust_exact import (
    synthesize_variant_layouts_by_cost,
    synthesize_variant_message_costs,
    synthesize_variant_plan_by_cost,
)


def _profile(topology, starts, *, overhead=0, groups=(), reduction=None):
    return PerformanceProfile(
        topology,
        tuple(
            LinkPerformance(link.source, link.target, start, 1_000_000_000)
            for link, start in zip(topology.links, starts, strict=True)
        ),
        groups,
        reduction,
        overhead,
    )


class VariantCostSynthesisLimitsTest(unittest.TestCase):
    def test_local_plan_needs_no_solver_and_no_active_round_overhead(self):
        profile = _profile(Topology(1, ()), (), overhead=41)
        with patch.dict("sys.modules", {"z3": None}):
            result = synthesize_variant_plan_by_cost(
                Request("allgather", 2),
                {"a": profile, "b": profile},
                max_rounds=0,
                timeout_ms=1000,
                count=2,
                element_bytes=2,
            )
        self.assertEqual(
            (result.status, result.lower_bound_ns, result.upper_bound_ns),
            ("optimal", 0, 0),
        )
        self.assertEqual(replay_plan(result.plan, ((1, -2),)).values, ((1, -2),))

    def test_distinguishes_cut_unreachability_round_limit_and_work_limit(self):
        direct = _profile(Topology(2, (Link(0, 1),)), (1,))
        missing = _profile(Topology(2, ()), ())
        request = Request("broadcast", 1, 0)
        options = dict(timeout_ms=1000, count=1, element_bytes=1)
        unreachable = synthesize_variant_plan_by_cost(
            request, {"direct": direct, "offline": missing}, max_rounds=3, **options
        )
        limited = synthesize_variant_plan_by_cost(
            request, {"direct": direct}, max_rounds=0, **options
        )
        exhausted = synthesize_variant_plan_by_cost(
            request, {"direct": direct}, max_rounds=1, max_work_items=1, **options
        )
        self.assertEqual(
            (unreachable.status, limited.status, exhausted.status),
            ("unreachable", "infeasible", "work-limit"),
        )
        for result in (unreachable, limited, exhausted):
            self.assertIsNone(result.plan)

    def test_layouts_keep_unaligned_sizes_and_stable_ties(self):
        profiles = {"offline": _profile(Topology(1, ()), ())}
        options = dict(max_rounds=0, timeout_ms=1000, count=6, element_bytes=2)
        result = synthesize_variant_layouts_by_cost(
            Request("allgather", 2), profiles, chunk_counts=(7, 3, 2, 2), **options
        )
        self.assertEqual((result.status, result.upper_bound_ns), ("optimal", 0))
        self.assertEqual(result.plan.request.chunks, 2)
        self.assertEqual(
            [(proof.chunks, proof.status) for proof in result.proofs],
            [(2, "optimal"), (3, "optimal"), (7, "unaligned")],
        )
        unaligned = synthesize_variant_layouts_by_cost(
            Request("allgather", 2), profiles, chunk_counts=(4, 5), **options
        )
        self.assertEqual(unaligned.status, "unaligned")
        self.assertIsNone(unaligned.lower_bound_ns)
        self.assertIsNone(unaligned.plan)

    def test_custom_request_keeps_its_declared_chunks(self):
        profiles = {"offline": _profile(Topology(1, ()), ())}
        request = CustomRequest((1,), (((Slot(0, 0),),),))
        options = dict(
            max_rounds=0, timeout_ms=1000, elements_per_chunk=3, element_bytes=2
        )
        result = synthesize_variant_layouts_by_cost(request, profiles, **options)
        self.assertEqual((result.status, result.proofs[0].chunks), ("optimal", None))
        self.assertEqual(result.plan.request, request)
        with self.assertRaisesRegex(ValueError, "declared chunk layout"):
            synthesize_variant_layouts_by_cost(
                request, profiles, chunk_counts=(1, 2), **options
            )

    def test_cancellation_stops_remaining_layouts_after_first_signal(self):
        profiles = {"local": _profile(Topology(1, ()), ())}
        polls = []

        def cancel_once():
            polls.append(None)
            return len(polls) == 2

        result = synthesize_variant_layouts_by_cost(
            Request("allgather", 1),
            profiles,
            max_rounds=0,
            timeout_ms=1000,
            count=6,
            element_bytes=1,
            chunk_counts=(1, 2, 3, 4, 6),
            cancel=cancel_once,
        )
        self.assertEqual(len(polls), 2)
        self.assertEqual(
            [proof.status for proof in result.proofs],
            ["optimal", "cancelled", "cancelled", "unaligned", "cancelled"],
        )
        self.assertEqual(
            (result.status, result.lower_bound_ns, result.upper_bound_ns),
            ("optimal", 0, 0),
        )
        self.assertEqual(result.plan.request.chunks, 1)


@unittest.skipUnless(find_spec("z3"), "z3-solver is an optional dependency")
class VariantCostSynthesisTest(unittest.TestCase):
    def test_shared_graph_finds_a_different_optimal_route_for_larger_messages(self):
        topology = Topology(4, (Link(0, 1), Link(0, 2), Link(1, 3), Link(2, 3)))

        def profile(start):
            return PerformanceProfile(
                topology,
                (
                    LinkPerformance(0, 1, 0, 1_000_000_000),
                    LinkPerformance(0, 2, 0, 1_000_000_000),
                    LinkPerformance(1, 3, 0, 250_000_000),
                    LinkPerformance(2, 3, start, 1_000_000_000),
                ),
            )

        request = Request("broadcast", 1, 0)
        profiles = {"low-startup": profile(20), "high-startup": profile(25)}
        options = dict(max_rounds=2, timeout_ms=4000, element_bytes=1)
        constructed = []
        create = exact._Encoding.__init__

        def track(encoding, *args, **kwargs):
            constructed.append(encoding)
            create(encoding, *args, **kwargs)

        with patch.object(exact._Encoding, "__init__", new=track):
            points = synthesize_variant_message_costs(
                request, profiles, message_bytes=(16, 3, 1), **options
            )
        self.assertEqual(len(constructed), 1)
        for point, expected in zip(
            points, ((1, 5, 1), (3, 15, 1), (16, 57, 2)), strict=True
        ):
            size, cost, relay = expected
            self.assertEqual(point.message_bytes, size)
            result = point.synthesis
            self.assertEqual(
                (result.status, result.lower_bound_ns, result.upper_bound_ns),
                ("optimal", cost, cost),
            )
            self.assertIn(
                (relay, 3),
                [
                    (op.source.rank, op.target.rank)
                    for row in result.plan.rounds
                    for op in row
                ],
            )
            separated = synthesize_variant_layouts_by_cost(
                request, profiles, count=size, **options
            )
            self.assertEqual(result.upper_bound_ns, separated.upper_bound_ns)
            self.assertEqual(
                replay_plan(result.plan, ((31,), (), (), ())).values, ((31,),) * 4
            )

    def test_message_sizes_keep_unaligned_layouts_for_collective_extent(self):
        topology = Topology(2, (Link(0, 1), Link(1, 0)))
        points = synthesize_variant_message_costs(
            Request("allgather", 1),
            {"pair": _profile(topology, (0, 0))},
            message_bytes=(2, 6),
            element_bytes=1,
            max_rounds=3,
            timeout_ms=1000,
            chunk_counts=(2, 3),
        )
        self.assertEqual(points[0].synthesis.status, "unaligned")
        self.assertEqual(points[1].synthesis.status, "optimal")
        self.assertEqual(points[1].synthesis.plan.request.chunks, 3)
        self.assertEqual(points[1].synthesis.upper_bound_ns, 3)

    def test_cancellation_prices_a_model_returned_by_an_earlier_query(self):
        topology = Topology(2, (Link(0, 1),))
        calls = []
        query = exact._Encoding._query

        def once(encoding, facts, subject):
            calls.append(subject)
            return query(encoding, facts, subject)

        with patch.object(exact._Encoding, "_query", new=once):
            result = synthesize_variant_plan_by_cost(
                Request("broadcast", 1, 0),
                {"direct": _profile(topology, (4,))},
                max_rounds=1,
                timeout_ms=1000,
                count=2,
                element_bytes=1,
                cancel=lambda: bool(calls),
            )
        self.assertEqual(len(calls), 1)
        self.assertEqual(
            (result.status, result.lower_bound_ns, result.upper_bound_ns),
            ("cancelled", 0, 6),
        )
        self.assertEqual(replay_plan(result.plan, ((13,), ())).values, ((13,), (13,)))

    def test_layouts_compare_the_same_call_with_independent_pipeline_costs(self):
        topology = Topology(3, (Link(0, 1), Link(1, 2)))
        profiles = {
            "nominal": _profile(topology, (0, 0)),
            "startup": _profile(topology, (1, 0)),
        }
        result = synthesize_variant_layouts_by_cost(
            Request("broadcast", 1, 0),
            profiles,
            max_rounds=4,
            timeout_ms=4000,
            count=12,
            element_bytes=1,
            chunk_counts=(5, 2, 3, 1),
        )
        self.assertEqual(
            (result.status, result.lower_bound_ns, result.upper_bound_ns),
            ("optimal", 19, 19),
        )
        # The first hop may overlap the second but takes an extra ns per chunk.
        expected = [(chunks + 1) * (12 // chunks) + chunks for chunks in (1, 2, 3)]
        self.assertEqual(
            [(proof.lower_bound_ns, proof.upper_bound_ns) for proof in result.proofs],
            [(cost, cost) for cost in expected] + [(None, None)],
        )
        self.assertEqual(result.plan.request.chunks, 3)
        self.assertEqual(
            replay_plan(result.plan, ((1, 4, -3), (), ())).values, ((1, 4, -3),) * 3
        )

    def test_unproved_layout_keeps_global_lower_bound_and_prior_witness(self):
        profile = _profile(Topology(2, (Link(0, 1),)), (0,))
        search = exact._bounds_for_search
        deadlines = []

        def stop_second_layout(topology, goals, layout, deadline):
            deadlines.append(deadline)
            if len(goals) == 2:
                raise exact._ExactUnproved("timeout", "shared solver deadline")
            return search(topology, goals, layout, deadline)

        with patch.object(exact, "_bounds_for_search", side_effect=stop_second_layout):
            result = synthesize_variant_layouts_by_cost(
                Request("broadcast", 1, 0),
                {"direct": profile},
                max_rounds=2,
                timeout_ms=4000,
                count=2,
                element_bytes=1,
                chunk_counts=(2, 1),
            )
        self.assertEqual(len(deadlines), 2)
        self.assertEqual(deadlines[0], deadlines[1])
        self.assertEqual(
            (result.status, result.lower_bound_ns, result.upper_bound_ns),
            ("incomplete", 0, 2),
        )
        self.assertEqual(result.plan.request.chunks, 1)
        self.assertEqual(
            [proof.status for proof in result.proofs], ["optimal", "timeout"]
        )

    def test_proves_one_schedule_minimizes_the_worst_fabric_duration(self):
        topology = Topology(4, (Link(0, 1), Link(0, 2), Link(1, 3), Link(2, 3)))
        profiles = {
            "first": _profile(topology, (0, 0, 0, 20)),
            "second": _profile(topology, (0, 0, 99, 1)),
        }
        request = Request("broadcast", 1, 0)
        result = synthesize_variant_plan_by_cost(
            request,
            profiles,
            max_rounds=2,
            timeout_ms=4000,
            count=1,
            element_bytes=1,
            initial_plan=compile_plan(topology, request),
        )
        self.assertEqual(
            (result.status, result.lower_bound_ns, result.upper_bound_ns),
            ("optimal", 22, 22),
        )
        arrivals = [
            (operation.source.rank, operation.target.rank)
            for row in result.plan.rounds
            for operation in row
            if isinstance(operation, Transfer)
        ]
        self.assertIn((2, 3), arrivals)
        self.assertEqual(
            [cost.duration_ns for _, cost in result.cost.by_variant], [22, 3]
        )
        self.assertEqual(
            replay_plan(result.plan, ((41,), (), (), ())).values, ((41,),) * 4
        )

    def test_timeout_retains_a_verified_initial_plan(self):
        topology = Topology(4, (Link(0, 1), Link(0, 2), Link(1, 3), Link(2, 3)))
        profiles = {
            "first": _profile(topology, (0, 0, 0, 20)),
            "second": _profile(topology, (0, 0, 99, 1)),
        }
        request = Request("broadcast", 1, 0)
        initial = compile_plan(topology, request)
        with patch.object(
            exact._Encoding,
            "_query",
            side_effect=exact._ExactUnproved("timeout", "solver deadline"),
        ):
            result = synthesize_variant_plan_by_cost(
                request,
                profiles,
                max_rounds=2,
                timeout_ms=4000,
                count=1,
                element_bytes=1,
                initial_plan=initial,
            )
        self.assertEqual(
            (result.status, result.lower_bound_ns, result.upper_bound_ns),
            ("timeout", 0, 101),
        )
        self.assertEqual(result.plan, initial)
        self.assertIn("solver deadline", result.detail)

    def test_refuses_initial_plans_for_another_layout_or_round_limit(self):
        topology = Topology(2, (Link(0, 1),))
        profiles = {"one": _profile(topology, (0,))}
        request = Request("broadcast", 1, 0)
        bad = compile_plan(topology, Request("broadcast", 2, 0))
        options = dict(count=1, element_bytes=1, timeout_ms=1000)
        with self.assertRaisesRegex(ValueError, "requested chunk layout"):
            synthesize_variant_plan_by_cost(
                request, profiles, max_rounds=3, initial_plan=bad, **options
            )
        with self.assertRaisesRegex(ValueError, "round horizon"):
            synthesize_variant_plan_by_cost(
                request,
                profiles,
                max_rounds=0,
                initial_plan=compile_plan(topology, request),
                **options,
            )

    def test_uses_the_maximum_of_total_times_instead_of_summing_per_round_maxima(self):
        topology = Topology(3, (Link(0, 1), Link(1, 2)))
        profiles = {
            "slow-first": _profile(topology, (10, 0)),
            "slow-second": _profile(topology, (0, 10)),
        }
        result = synthesize_variant_plan_by_cost(
            Request("broadcast", 1, 0),
            profiles,
            max_rounds=4,
            timeout_ms=4000,
            count=1,
            element_bytes=1,
        )
        self.assertEqual(
            (result.status, result.lower_bound_ns, result.upper_bound_ns),
            ("optimal", 12, 12),
        )
        self.assertEqual(len(result.plan.rounds), 2)
        self.assertEqual(result.cost.limiting_variants, ("slow-first", "slow-second"))

    def test_prices_named_groups_even_if_they_include_an_excluded_edge(self):
        links = (Link(0, 1), Link(0, 2))
        shared = Topology(
            3,
            (*links, Link(2, 1)),
            (CapacityGroup("uplink", 2, ((0, 1), (0, 2), (2, 1))),),
        )
        other = Topology(3, links)
        profiles = {
            "shared": _profile(
                shared,
                (0, 0, 0),
                overhead=3,
                groups=(GroupPerformance("uplink", 5, 500_000_000),),
            ),
            "plain": _profile(other, (0, 0), overhead=3),
        }
        result = synthesize_variant_plan_by_cost(
            Request("broadcast", 1, 0),
            profiles,
            max_rounds=2,
            timeout_ms=4000,
            count=2,
            element_bytes=2,
        )
        self.assertEqual((result.status, result.upper_bound_ns), ("optimal", 24))
        self.assertEqual(result.cost.limiting_variants, ("shared",))
        self.assertEqual(result.plan.topology.links, links)
        self.assertEqual(len(result.plan.rounds), 1)

    def test_reduction_time_uses_the_active_fabric_profile(self):
        topology = Topology(2, (Link(0, 1), Link(1, 0)))
        profiles = {
            "fast": _profile(
                topology, (0, 0), reduction=ReductionPerformance(0, 1_000_000_000)
            ),
            "slow": _profile(
                topology, (0, 0), reduction=ReductionPerformance(10, 1_000_000_000)
            ),
        }
        result = synthesize_variant_plan_by_cost(
            Request("allreduce", 1),
            profiles,
            max_rounds=3,
            timeout_ms=4000,
            count=1,
            element_bytes=1,
        )
        self.assertEqual((result.status, result.upper_bound_ns), ("optimal", 12))
        self.assertEqual(replay_plan(result.plan, ((11,), (-3,))).values, ((8,), (8,)))


if __name__ == "__main__":
    unittest.main()
