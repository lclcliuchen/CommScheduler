# Licensed under the MIT License.

import unittest
from importlib.util import find_spec
from unittest.mock import patch

from msccl import exact
from msccl.model import CapacityGroup, Link, Request, Topology, Transfer
from msccl.planner import compile_plan
from msccl.performance import (
    GroupPerformance,
    LinkPerformance,
    PerformanceProfile,
    ReductionPerformance,
)
from msccl.replay import replay_plan
from msccl.robust_exact import synthesize_variant_plan_by_cost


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


@unittest.skipUnless(find_spec("z3"), "z3-solver is an optional dependency")
class VariantCostSynthesisTest(unittest.TestCase):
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
