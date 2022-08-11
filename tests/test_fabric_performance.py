import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from test_cli import command
from test_fabric_topology import _heterogeneous_fabric

from msccl import (
    GroupPerformance,
    LinkPerformance,
    PerformanceProfile,
    ReductionPerformance,
    Topology,
    compile_distributed_alltoall,
    estimate_plan_cost,
    transplant_plan,
)
from msccl.fabric_io import composed_fabric_document
from msccl.fabric_performance import (
    fabric_performance_profile_document,
    read_fabric_performance_profile,
)
from msccl.fabric_topology import compose_fabric
from msccl.io import plan_document


def named_performance_case():
    hosts, links, groups = _heterogeneous_fabric()
    source = compose_fabric(hosts, links, groups)
    profile = PerformanceProfile(
        source.topology,
        tuple(
            LinkPerformance(
                link.source,
                link.target,
                5 + ordinal,
                1_000_000_000 + ordinal * 50_000_000,
            )
            for ordinal, link in enumerate(source.topology.links)
        ),
        tuple(
            GroupPerformance(
                group.name, 8 + ordinal, 700_000_000 + 50_000_000 * ordinal
            )
            for ordinal, group in enumerate(source.topology.capacity_groups)
        ),
        reduction=ReductionPerformance(7, 800_000_000),
        round_overhead_ns=3,
    )
    return source, compose_fabric(tuple(reversed(hosts)), links, groups), profile


class FabricPerformanceTests(unittest.TestCase):
    def test_named_rates_round_trip_and_bind_to_the_reordered_hosts(self):
        source, target, profile = named_performance_case()
        named = json.loads(
            json.dumps(fabric_performance_profile_document(source, profile))
        )
        self.assertEqual(read_fabric_performance_profile(source, named), profile)
        rebound = read_fabric_performance_profile(target, named)
        ranks = {location: rank for rank, location in enumerate(target.locations)}
        mapping = tuple(ranks[location] for location in source.locations)
        self.assertNotEqual(mapping, tuple(range(source.topology.ranks)))
        self.assertEqual(
            set(rebound.links),
            {
                LinkPerformance(
                    mapping[link.source],
                    mapping[link.target],
                    link.startup_ns,
                    link.bytes_per_second,
                )
                for link in profile.links
            },
        )
        self.assertEqual(rebound.groups, profile.groups)
        self.assertEqual(rebound.reduction, profile.reduction)
        plan = compile_distributed_alltoall(source.topology, source.groups).plan
        target_plan = transplant_plan(plan, target.topology, mapping)
        original = estimate_plan_cost(plan, profile, count=64, element_bytes=4)
        moved = estimate_plan_cost(target_plan, rebound, count=64, element_bytes=4)
        self.assertEqual(moved.duration_ns, original.duration_ns)
        self.assertEqual(moved.wire_bytes, original.wire_bytes)
        self.assertEqual(
            [row.duration_ns for row in moved.rounds],
            [row.duration_ns for row in original.rounds],
        )

    def test_requires_complete_link_and_group_profiles_after_binding(self):
        fabric, _, profile = named_performance_case()
        original = fabric_performance_profile_document(fabric, profile)
        for change, pattern in (
            (
                lambda value: value["links"][0].update(source=["rack/a", "GPU9"]),
                "unknown device 'GPU9'",
            ),
            (lambda value: value["links"].pop(), "each directed topology link"),
            (lambda value: value["groups"].pop(), "each topology capacity group"),
            (
                lambda value: value["links"][0].update(bytes_per_second=0),
                "bytes_per_second",
            ),
        ):
            named = deepcopy(original)
            change(named)
            with (
                self.subTest(pattern=pattern),
                self.assertRaisesRegex(ValueError, pattern),
            ):
                read_fabric_performance_profile(fabric, named)

        other = PerformanceProfile(Topology(1, ()), ())
        with self.assertRaisesRegex(ValueError, "must describe the same topology"):
            fabric_performance_profile_document(fabric, other)

    def test_bound_cli_profile_is_readable_by_the_cost_command(self):
        source, _, profile = named_performance_case()
        schedule = compile_distributed_alltoall(source.topology, source.groups).plan
        named = json.dumps(fabric_performance_profile_document(source, profile))
        expected = estimate_plan_cost(schedule, profile, count=64, element_bytes=4)
        with TemporaryDirectory() as directory:
            paths = {
                key: Path(directory) / f"{key}.json"
                for key in ("fabric", "schedule", "profile")
            }
            paths["fabric"].write_text(
                json.dumps(composed_fabric_document(source)), encoding="utf-8"
            )
            paths["schedule"].write_text(
                json.dumps(plan_document(schedule)), encoding="utf-8"
            )
            bound = command(
                "bind-fabric-profile",
                paths["fabric"],
                "-",
                "-o",
                paths["profile"],
                stdin=named,
            )
            self.assertEqual(bound.returncode, 0, bound.stderr)
            priced = command(
                "estimate-cost",
                paths["schedule"],
                "--profile",
                paths["profile"],
                "--count",
                64,
                "--element-bytes",
                4,
            )
            self.assertEqual(priced.returncode, 0, priced.stderr)
            self.assertEqual(
                json.loads(priced.stdout)["duration_ns"], expected.duration_ns
            )
