# Licensed under the MIT License.

import unittest

from msccl.model import CapacityGroup, Link, Request, Topology
from msccl.performance import GroupPerformance, LinkPerformance, PerformanceProfile
from msccl.planner import compile_plan
from msccl.robust_portfolio import quote_variant_portfolio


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


if __name__ == "__main__":
    unittest.main()
