# Licensed under the MIT License.

import unittest
from dataclasses import replace
from itertools import product

from msccl.model import CapacityGroup, Link, Request, Topology
from msccl.performance import GroupPerformance, LinkPerformance, PerformanceProfile
from msccl.planner import compile_plan
from msccl.replay import replay_plan
from msccl.robust import (
    CapacityGroupSource,
    LinkLimit,
    MissingLink,
    certify_variant_bounds,
    estimate_variant_costs,
    inspect_variant_topologies,
    intersect_topologies,
    plan_for_variants,
    validate_across_variants,
    validate_variant_bounds,
)


def _variants():
    east = Topology(
        4,
        (Link(0, 1, 4, 2), Link(0, 2, 2, 4), Link(1, 2, 5, 3), Link(2, 3)),
        (
            CapacityGroup("wide", 3, ((0, 1), (1, 2), (2, 3))),
            CapacityGroup("retired", 1, ((2, 3),)),
            CapacityGroup("shared", 1, ((0, 1), (2, 3))),
        ),
    )
    west = Topology(
        4,
        (Link(0, 1, 2, 6), Link(0, 2, 2, 9), Link(1, 2, 7), Link(2, 0)),
        (
            CapacityGroup("wide", 5, ((0, 1), (0, 2), (1, 2))),
            CapacityGroup("same", 2, ((0, 1), (1, 2))),
            CapacityGroup("shared", 2, ((0, 2), (1, 2))),
        ),
    )
    return {"east": east, "west": west}


def _fits(topology, load):
    capacities = {(link.source, link.target): link.capacity for link in topology.links}
    return all(
        count <= capacities.get(edge, 0) for edge, count in load.items()
    ) and all(
        sum(load.get(edge, 0) for edge in group.links) <= group.capacity
        for group in topology.capacity_groups
    )


def _broadcast_variants():
    return {
        "normal": Topology(3, (Link(0, 1, 2), Link(0, 2, 2, 5), Link(2, 1, 1, 2))),
        "maintenance": Topology(3, (Link(0, 2, 1, 3), Link(2, 1, 2, 4), Link(1, 2))),
    }


class TopologyIntersectionTest(unittest.TestCase):
    def test_preserves_projected_shared_constraints_and_isolated_rank(self):
        variants = _variants()
        common = intersect_topologies(variants)
        self.assertEqual(common.ranks, 4)
        self.assertEqual(
            common.links, (Link(0, 1, 2, 6), Link(0, 2, 2, 9), Link(1, 2, 5, 3))
        )
        self.assertEqual(
            {group.links: group.capacity for group in common.capacity_groups},
            {
                ((0, 1),): 1,
                ((0, 1), (0, 2), (1, 2)): 5,
                ((0, 1), (1, 2)): 2,
                ((0, 2), (1, 2)): 2,
            },
        )
        self.assertEqual(
            common, intersect_topologies(dict(reversed(tuple(variants.items()))))
        )

    def test_round_feasibility_equals_the_conjunction_of_original_limits(self):
        variants = _variants()
        common = intersect_topologies(variants)
        edges = ((0, 1), (0, 2), (1, 2), (2, 0), (2, 3))
        for counts in product(range(5), range(4), range(8), range(2), range(2)):
            with self.subTest(counts=counts):
                load = dict(zip(edges, counts, strict=True))
                self.assertEqual(
                    _fits(common, load),
                    all(_fits(topology, load) for topology in variants.values()),
                )

    def test_disjoint_variants_produce_a_topology_without_links(self):
        variants = {
            "outbound": Topology(2, (Link(0, 1),)),
            "inbound": Topology(2, (Link(1, 0),)),
        }
        self.assertEqual(intersect_topologies(variants), Topology(2, ()))

    def test_reports_link_limit_ties_and_the_fabrics_missing_each_link(self):
        variants = _variants()
        report = inspect_variant_topologies(variants)
        self.assertEqual(report.topology, intersect_topologies(variants))
        self.assertEqual(
            report.link_limits,
            (
                LinkLimit(Link(0, 1, 2, 6), ("west",), ("west",)),
                LinkLimit(Link(0, 2, 2, 9), ("east", "west"), ("west",)),
                LinkLimit(Link(1, 2, 5, 3), ("east",), ("east",)),
            ),
        )
        self.assertEqual(
            report.missing_links,
            (MissingLink((2, 0), ("east",)), MissingLink((2, 3), ("west",))),
        )
        self.assertEqual(
            report, inspect_variant_topologies(dict(reversed(tuple(variants.items()))))
        )

    def test_attributes_projected_shared_limits_to_tied_original_groups(self):
        variants = _variants()
        east = variants["east"]
        aliases = (
            CapacityGroup("narrow", 2, ((0, 1), (1, 2), (2, 3))),
            CapacityGroup("narrow-secondary", 2, ((0, 1), (1, 2))),
        )
        variants["east"] = replace(
            east, capacity_groups=(*east.capacity_groups, *aliases)
        )
        report = inspect_variant_topologies(variants)
        self.assertEqual(
            {item.group.links: item.limiting_groups for item in report.group_limits},
            {
                ((0, 1),): (CapacityGroupSource("east", "shared"),),
                ((0, 1), (0, 2), (1, 2)): (CapacityGroupSource("west", "wide"),),
                ((0, 1), (1, 2)): (
                    CapacityGroupSource("east", "narrow"),
                    CapacityGroupSource("east", "narrow-secondary"),
                    CapacityGroupSource("west", "same"),
                ),
                ((0, 2), (1, 2)): (CapacityGroupSource("west", "shared"),),
            },
        )

    def test_requires_named_topologies_with_one_rank_count(self):
        valid = Topology(1, ())
        for invalid in (
            {},
            [valid],
            {"": valid},
            {" padded": valid},
            {1: valid},
            {"no": {}},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                intersect_topologies(invalid)
        with self.assertRaisesRegex(ValueError, "same number of ranks"):
            intersect_topologies({"one": valid, "two": Topology(2, ())})


class VariantValidationTest(unittest.TestCase):
    def setUp(self):
        self.link = Link(0, 1, 2)
        self.topology = Topology(2, (self.link,))
        self.plan = compile_plan(self.topology, Request("broadcast", 2, root=0))

    def test_checks_rounds_on_original_fabrics_and_retains_group_names(self):
        with_group = Topology(
            2, (self.link,), (CapacityGroup("physical-rail", 2, ((0, 1),)),)
        )
        reports = validate_across_variants(
            self.plan, {"second": self.topology, "first": with_group}
        )
        self.assertEqual(tuple(reports), ("first", "second"))
        self.assertEqual(reports["first"].capacity_group_peaks, (("physical-rail", 2),))
        self.assertEqual(reports["second"].capacity_group_peaks, ())
        self.assertEqual(reports["first"].rounds, reports["second"].rounds)
        self.assertEqual(reports["first"].transfers, 2)
        self.assertIs(self.plan.topology, self.topology)

    def test_identifies_the_original_fabric_and_its_failed_constraint(self):
        weak = Topology(2, (Link(0, 1),))
        shared = Topology(
            2, (self.link,), (CapacityGroup("physical-rail", 1, ((0, 1),)),)
        )
        for bad, reason in (
            (Topology(2, ()), "missing link 0->1"),
            (weak, "capacity of link 0->1"),
            (shared, "capacity of group 'physical-rail'"),
        ):
            with (
                self.subTest(reason=reason),
                self.assertRaisesRegex(ValueError, f"variant 'stressed': .*{reason}"),
            ):
                validate_across_variants(
                    self.plan, {"normal": self.topology, "stressed": bad}
                )

    def test_rejects_mismatched_plan_and_variant_rank_counts(self):
        with self.assertRaisesRegex(
            ValueError, "plan and variants.*same number of ranks"
        ):
            validate_across_variants(self.plan, {"small": Topology(1, ())})


class VariantPlanningTest(unittest.TestCase):
    def test_plans_one_route_and_replays_identical_values_and_provenance(self):
        variants = _broadcast_variants()
        request = Request("broadcast", 2, root=0)
        naive = compile_plan(variants["normal"], request)
        with self.assertRaisesRegex(ValueError, "maintenance.*missing link 0->1"):
            validate_across_variants(naive, variants)

        plan = plan_for_variants(variants, request, routing="compare")
        self.assertEqual(plan.topology, intersect_topologies(variants))
        self.assertEqual(
            plan,
            plan_for_variants(
                dict(reversed(tuple(variants.items()))), request, routing="compare"
            ),
        )
        source = replay_plan(plan, ((17, -9), (), ()))
        self.assertEqual(source.values, ((17, -9),) * 3)
        for name, topology in variants.items():
            with self.subTest(name=name):
                actual = replay_plan(
                    replace(plan, topology=topology), ((17, -9), (), ())
                )
                self.assertEqual(actual.values, source.values)
                self.assertEqual(actual.origins, source.origins)

    def test_individually_reachable_fabrics_can_lack_a_common_route(self):
        variants = {
            "direct": Topology(3, (Link(0, 1), Link(0, 2))),
            "relay": Topology(3, (Link(0, 2), Link(2, 1))),
        }
        request = Request("broadcast", 1, root=0)
        for topology in variants.values():
            per_fabric = compile_plan(topology, request)
            self.assertEqual(
                replay_plan(per_fabric, ((27,), (), ())).values, ((27,),) * 3
            )
        with self.assertRaisesRegex(ValueError, r"rank 0 cannot reach ranks \[1\]"):
            plan_for_variants(variants, request)


class VariantBoundsTest(unittest.TestCase):
    def test_certifies_unreachable_common_route_without_rejecting_either_fabric(self):
        variants = {
            "direct": Topology(3, (Link(0, 1), Link(0, 2))),
            "relay": Topology(3, (Link(0, 2), Link(2, 1))),
        }
        request = Request("broadcast", 1, root=0)
        report = certify_variant_bounds(variants, request)
        validate_variant_bounds(variants, request, report)
        self.assertEqual(report.common.status, "unreachable")
        self.assertIsNone(report.common.rounds)
        self.assertEqual(report.common.congestion.capacity, 0)
        self.assertEqual(
            [(name, bound.status, bound.rounds) for name, bound in report.by_variant],
            [("direct", "complete", 1), ("relay", "complete", 2)],
        )

    def test_checks_capacity_covers_and_refuses_missing_variant_certificates(self):
        variants = {
            "direct": Topology(2, (Link(0, 1, 2),)),
            "busy": Topology(2, (Link(0, 1),)),
        }
        request = Request("broadcast", 3, root=0)
        report = certify_variant_bounds(variants, request)
        validate_variant_bounds(variants, request, report)
        self.assertEqual(report.common.rounds, 3)
        self.assertEqual([bound.rounds for _, bound in report.by_variant], [3, 2])
        with self.assertRaisesRegex(ValueError, "do not match the named fabrics"):
            validate_variant_bounds(
                variants, request, replace(report, by_variant=report.by_variant[1:])
            )

        name, bound = report.by_variant[0]
        forged = replace(
            bound,
            congestion=replace(bound.congestion, capacity=0),
            status="unreachable",
        )
        damaged = replace(report, by_variant=((name, forged), report.by_variant[1]))
        with self.assertRaisesRegex(ValueError, "variant 'busy':"):
            validate_variant_bounds(variants, request, damaged)

    def test_bounded_search_retains_incomplete_results_in_every_fabric(self):
        variants = _broadcast_variants()
        request = Request("broadcast", 4, root=0)
        report = certify_variant_bounds(variants, request, max_work_items=1)
        self.assertEqual(report.common.status, "incomplete")
        self.assertTrue(
            all(bound.status == "incomplete" for _, bound in report.by_variant)
        )
        validate_variant_bounds(variants, request, report)


class VariantCostTest(unittest.TestCase):
    def test_prices_peer_transfers_and_original_shared_resources_in_each_profile(self):
        normal = Topology(2, (Link(0, 1, 2),))
        shared = Topology(
            2, normal.links, (CapacityGroup("shared-port", 2, ((0, 1),)),)
        )
        profile = PerformanceProfile(
            normal, (LinkPerformance(0, 1, 4, 1_000_000_000),), round_overhead_ns=5
        )
        busy = PerformanceProfile(
            shared,
            (LinkPerformance(0, 1, 1, 1_000_000_000),),
            (GroupPerformance("shared-port", 7, 500_000_000),),
            round_overhead_ns=4,
        )
        plan = plan_for_variants(
            {"normal": normal, "busy": shared}, Request("broadcast", 2, 0)
        )
        report = estimate_variant_costs(
            plan, {"normal": profile, "busy": busy}, count=4, element_bytes=2
        )
        self.assertEqual([name for name, _ in report.by_variant], ["busy", "normal"])
        self.assertEqual([cost.duration_ns for _, cost in report.by_variant], [27, 17])
        self.assertEqual([cost.wire_bytes for _, cost in report.by_variant], [8, 8])
        self.assertEqual(
            (report.worst_duration_ns, report.limiting_variants), (27, ("busy",))
        )
        ties = estimate_variant_costs(
            plan, {"b": busy, "a": busy}, count=4, element_bytes=2
        )
        self.assertEqual(ties.limiting_variants, ("a", "b"))

    def test_cost_estimation_reports_a_named_incompatible_fabric(self):
        topology = Topology(2, (Link(0, 1, 2),))
        plan = compile_plan(topology, Request("broadcast", 2, 0))
        missing = PerformanceProfile(Topology(2, ()), ())
        with self.assertRaisesRegex(ValueError, "variant 'offline': .*missing link"):
            estimate_variant_costs(plan, {"offline": missing}, count=4, element_bytes=2)


if __name__ == "__main__":
    unittest.main()
