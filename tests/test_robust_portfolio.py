# Licensed under the MIT License.

import unittest
from dataclasses import replace
from itertools import combinations, product

from commscheduler.model import CapacityGroup, Link, Request, Topology
from commscheduler.performance import (
    GroupPerformance,
    LinkPerformance,
    PerformanceProfile,
    _Budget,
)
from commscheduler.planner import compile_plan
from commscheduler.replay import replay_plan
from commscheduler.robust_portfolio import (
    _minimum_cover,
    quote_variant_portfolio,
    select_variant_portfolio,
    validate_variant_assignments,
)


def profile(topology, *, startup=0, group_startup=0, overhead=0):
    return PerformanceProfile(
        topology,
        tuple(
            LinkPerformance(link.source, link.target, startup, 1_000_000_000)
            for link in topology.links
        ),
        tuple(
            GroupPerformance(group.name, group_startup, 1_000_000_000)
            for group in topology.capacity_groups
        ),
        round_overhead_ns=overhead,
    )


class VariantPortfolioQuotesTest(unittest.TestCase):
    def test_prices_subset_routes_on_their_original_fabrics(self):
        shared = (Link(0, 1), Link(0, 2))
        first = Topology(4, (*shared, Link(1, 3)))
        second = Topology(4, (*shared, Link(2, 3)))
        request = Request("broadcast", 1, 0)
        quotes = quote_variant_portfolio(
            {
                "second-route": compile_plan(second, request),
                "first-route": compile_plan(first, request),
            },
            {"cold": profile(second, startup=4), "active": profile(first, overhead=2)},
            count=2,
            element_bytes=2,
        )
        self.assertEqual([row.name for row in quotes], ["first-route", "second-route"])
        self.assertEqual(
            [
                [(quote.variant, quote.duration_ns) for quote in row.quotes]
                for row in quotes
            ],
            [[("active", 12), ("cold", None)], [("active", None), ("cold", 16)]],
        )
        self.assertIn("1->3", quotes[0].quotes[1].incompatible)
        self.assertIn("2->3", quotes[1].quotes[0].incompatible)

    def test_validates_original_shared_groups_and_round_costs(self):
        links = (Link(0, 1), Link(0, 2))
        unrestricted = Topology(3, links)
        constrained = Topology(
            3, links, (CapacityGroup("uplink", 1, ((0, 1), (0, 2))),)
        )
        request = Request("broadcast", 1, 0)
        quotes = quote_variant_portfolio(
            {
                "parallel": compile_plan(unrestricted, request),
                "serial": compile_plan(constrained, request),
            },
            {
                "links": profile(unrestricted, startup=1),
                "shared": profile(constrained, group_startup=7),
            },
            count=4,
            element_bytes=1,
        )
        self.assertEqual(
            [[quote.duration_ns for quote in row.quotes] for row in quotes],
            [[5, None], [10, 22]],
        )
        self.assertIn("uplink", quotes[0].quotes[1].incompatible)

    def test_marks_unaligned_chunking_but_refuses_a_different_contract(self):
        topology = Topology(2, (Link(0, 1), Link(1, 0)))
        profiles = {"one": profile(topology), "two": profile(topology, startup=2)}
        base = compile_plan(topology, Request("broadcast", 1, 0))
        plans = {
            "base": base,
            "partitioned": compile_plan(topology, Request("broadcast", 3, 0)),
        }
        quotes = quote_variant_portfolio(plans, profiles, count=2, element_bytes=1)
        self.assertEqual([quote.duration_ns for quote in quotes[0].quotes], [2, 4])
        for quote in quotes[1].quotes:
            self.assertIn("does not divide evenly", quote.incompatible)
        plans["partitioned"] = compile_plan(topology, Request("broadcast", 1, 1))
        with self.assertRaisesRegex(ValueError, "same collective contract"):
            quote_variant_portfolio(plans, profiles, count=2, element_bytes=1)

    def test_prices_all_variants_with_one_work_budget(self):
        topology = Topology(2, (Link(0, 1),))
        plan = compile_plan(topology, Request("broadcast", 1, 0))
        options = dict(count=2, element_bytes=1, max_work_items=30)
        plans = {"candidate": plan}
        self.assertEqual(
            quote_variant_portfolio(plans, {"normal": profile(topology)}, **options)[0]
            .quotes[0]
            .duration_ns,
            2,
        )
        with self.assertRaisesRegex(ValueError, "budget of 30 work items"):
            quote_variant_portfolio(
                plans,
                {"normal": profile(topology), "slow": profile(topology, startup=3)},
                **options,
            )


class VariantPortfolioSelectionTest(unittest.TestCase):
    def test_rechecks_assignment_operations_topology_and_recorded_duration(self):
        topology = Topology(2, (Link(0, 1),))
        call = dict(count=2, element_bytes=2)
        profiles = {
            "cold": profile(topology, startup=4),
            "hot": profile(topology, startup=1),
        }
        plan = compile_plan(topology, Request("broadcast", 1, 0))
        selected = select_variant_portfolio(
            {"route": plan}, profiles, max_plans=1, **call
        )
        actual = validate_variant_assignments(selected, profiles, **call)
        self.assertEqual(
            [(name, cost.duration_ns) for name, cost in actual.items()],
            [("cold", 8), ("hot", 5)],
        )
        self.assertEqual(actual["cold"].wire_bytes, 4)

        cold, hot = selected.assignments
        changed = {**profiles, "cold": profile(topology, startup=7)}
        with self.assertRaisesRegex(ValueError, "'cold' assignment duration"):
            validate_variant_assignments(selected, changed, **call)
        changed = {
            **profiles,
            "cold": profile(Topology(2, (Link(0, 1), Link(1, 0))), startup=4),
        }
        with self.assertRaisesRegex(ValueError, "'cold' assignment differs"):
            validate_variant_assignments(selected, changed, **call)
        invalid = replace(
            selected,
            assignments=(replace(cold, plan=replace(cold.plan, rounds=())), hot),
        )
        with self.assertRaisesRegex(ValueError, "'cold' assignment differs"):
            validate_variant_assignments(invalid, profiles, **call)
        with self.assertRaisesRegex(ValueError, "each named fabric exactly once"):
            validate_variant_assignments(
                replace(selected, assignments=(cold,)), profiles, **call
            )

    def test_minimum_cover_matches_independent_exhaustive_subsets(self):
        for masks in product(range(8), repeat=3):
            for cap in (1, 2, 3):
                eligible = [
                    choice
                    for count in range(1, cap + 1)
                    for choice in combinations(range(3), count)
                    if all(
                        any(masks[index] & (1 << bit) for index in choice)
                        for bit in range(3)
                    )
                ]
                expected = eligible[0] if eligible else None
                self.assertEqual(
                    _minimum_cover(masks, 7, cap, _Budget(1000)), expected, (masks, cap)
                )

    def test_required_candidates_bound_disjoint_fabric_covers(self):
        choices = tuple(1 << index for index in range(48))
        masks = (*choices, *choices[:5])
        full = (1 << 48) - 1
        self.assertEqual(
            _minimum_cover(masks, full, 48, _Budget(100)), tuple(range(48))
        )
        self.assertIsNone(_minimum_cover(masks, full, 47, _Budget(100)))

    def test_specialized_routes_scale_to_several_real_fabrics_in_one_budget(self):
        variants = 18
        shared = tuple(Link(0, rank) for rank in range(1, variants + 1))
        request = Request("broadcast", 1, 0)
        plans, profiles = {}, {}
        for rank in range(1, variants + 1):
            name = f"relay-{rank:02}"
            topology = Topology(variants + 2, (*shared, Link(rank, variants + 1)))
            plans[name] = compile_plan(topology, request)
            profiles[name] = profile(topology, startup=rank % 3, overhead=1)

        result = select_variant_portfolio(
            plans, profiles, max_plans=variants, count=2, element_bytes=2
        )
        self.assertEqual((result.status, result.worst_duration_ns), ("optimal", 14))
        self.assertEqual(result.selected, tuple(sorted(plans)))
        data = ((29,),) + ((),) * (variants + 1)
        for assignment in result.assignments:
            self.assertEqual(assignment.variant, assignment.candidate)
            self.assertEqual(
                replay_plan(assignment.plan, data).values, ((29,),) * (variants + 2)
            )

    def test_minimax_residency_with_known_active_fabrics(self):
        shared = (Link(0, 1), Link(0, 2))
        left_link, right_link = Link(1, 3), Link(2, 3)
        topology = Topology(4, (*shared, left_link, right_link))
        request = Request("broadcast", 1, 0)
        left = compile_plan(Topology(4, (*shared, left_link)), request)
        right = compile_plan(Topology(4, (*shared, right_link)), request)

        def slowed(edge):
            return PerformanceProfile(
                topology,
                tuple(
                    LinkPerformance(
                        link.source,
                        link.target,
                        99 if edge == link else 0,
                        1_000_000_000,
                    )
                    for link in topology.links
                ),
            )

        plans = {"right": right, "left-alias": left, "left": left}
        profiles = {"b": slowed(left_link), "a": slowed(right_link)}
        call = dict(count=1, element_bytes=1)
        one = select_variant_portfolio(plans, profiles, max_plans=1, **call)
        two = select_variant_portfolio(plans, profiles, max_plans=2, **call)
        self.assertEqual(
            (one.status, one.selected, one.worst_duration_ns),
            ("optimal", ("left",), 101),
        )
        self.assertEqual(
            (two.status, two.selected, two.worst_duration_ns),
            ("optimal", ("left", "right"), 2),
        )
        self.assertEqual(
            [(row.variant, row.candidate, row.duration_ns) for row in two.assignments],
            [("a", "left", 2), ("b", "right", 2)],
        )
        for assignment in two.assignments:
            self.assertEqual(assignment.plan.topology, topology)
            self.assertEqual(
                replay_plan(assignment.plan, ((12,), (), (), ())).values, ((12,),) * 4
            )

    def test_distinguishes_no_coverage_from_insufficient_residency(self):
        shared = (Link(0, 1), Link(0, 2))
        left = Topology(4, (*shared, Link(1, 3)))
        right = Topology(4, (*shared, Link(2, 3)))
        request = Request("broadcast", 1, 0)
        plans = {
            "left": compile_plan(left, request),
            "right": compile_plan(right, request),
        }
        profiles = {"left": profile(left), "right": profile(right)}
        call = dict(count=1, element_bytes=1)
        blocked = select_variant_portfolio(plans, profiles, max_plans=1, **call)
        self.assertEqual(
            (blocked.status, blocked.uncovered_variants), ("infeasible", ())
        )
        self.assertIn("within max_plans", blocked.detail)
        covered = select_variant_portfolio(plans, profiles, max_plans=2, **call)
        self.assertEqual((covered.status, covered.worst_duration_ns), ("optimal", 2))
        profiles["outage"] = profile(Topology(4, shared))
        uncovered = select_variant_portfolio(plans, profiles, max_plans=2, **call)
        self.assertEqual(
            (uncovered.status, uncovered.uncovered_variants),
            ("infeasible", ("outage",)),
        )
        self.assertEqual(uncovered.assignments, ())


if __name__ == "__main__":
    unittest.main()
