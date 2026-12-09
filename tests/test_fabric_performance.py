import json
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from test_cli import command
from test_fabric_topology import _heterogeneous_fabric

from commscheduler import (
    CapacityGroup,
    GroupPerformance,
    Link,
    LinkPerformance,
    PerformanceProfile,
    RankLocation,
    ReductionPerformance,
    Topology,
    compile_distributed_alltoall,
    estimate_plan_cost,
    read_performance_profile,
    transplant_plan,
)
from commscheduler.fabric_io import composed_fabric_document, read_fabric_layout
from commscheduler.fabric_performance import (
    fabric_performance_profile_document,
    project_fabric_performance_profile,
    read_fabric_performance_profile,
)
from commscheduler.fabric_topology import compose_fabric, select_fabric_devices
from commscheduler.io import plan_document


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
    def test_cli_projects_rates_to_a_peer_filtered_and_reordered_fabric(self):
        fixtures = Path(__file__).resolve().parents[1] / "examples/fabric-two-hosts"
        layout = json.loads((fixtures / "layout.json").read_text(encoding="utf-8"))
        source = read_fabric_layout(layout, capture_directory=fixtures)
        layout["hosts"][1]["capture"]["peer_access"] = [
            {"path": "right-peer-access.txt"}
        ]
        layout["hosts"].reverse()
        filtered = read_fabric_layout(layout, capture_directory=fixtures)
        with TemporaryDirectory() as directory:
            original = Path(directory) / "source.json"
            original.write_text(
                json.dumps(composed_fabric_document(source)), encoding="utf-8"
            )
            target = json.dumps(composed_fabric_document(filtered))
            flags = (
                "bind-fabric-profile",
                "-",
                fixtures / "performance.json",
                "--from-fabric",
                original,
            )
            failed = command(*flags, stdin=target)
            self.assertEqual(failed.returncode, 2, failed.stderr)
            self.assertIn("graph induced", failed.stderr)
            result = command(*flags, "--allow-removed-links", stdin=target)
            self.assertEqual(result.returncode, 0, result.stderr)
            price = read_performance_profile(json.loads(result.stdout))
            self.assertEqual(price.topology, filtered.topology)
            self.assertEqual(len(price.links), len(source.topology.links) - 2)
            failed = command(*flags[:3], "--allow-removed-links", stdin=target)
            self.assertEqual(failed.returncode, 2, failed.stderr)
            self.assertIn("--allow-removed-links requires --from-fabric", failed.stderr)

    def test_projection_can_keep_rates_after_an_explicit_link_removal(self):
        source, _, profile = named_performance_case()
        removed = (1, 2)
        surviving_groups = tuple(
            CapacityGroup(
                group.name,
                group.capacity,
                tuple(edge for edge in group.links if edge != removed),
            )
            for group in source.topology.capacity_groups
        )
        degraded = replace(
            source,
            topology=replace(
                source.topology,
                links=tuple(
                    link
                    for link in source.topology.links
                    if (link.source, link.target) != removed
                ),
                capacity_groups=surviving_groups,
            ),
        )
        with self.assertRaisesRegex(ValueError, "graph induced"):
            project_fabric_performance_profile(source, degraded, profile)
        bound = project_fabric_performance_profile(
            source, degraded, profile, allow_removed_links=True
        )
        self.assertEqual(
            bound.links,
            tuple(
                link for link in profile.links if (link.source, link.target) != removed
            ),
        )
        self.assertEqual(bound.groups, profile.groups)
        self.assertEqual(bound.topology.capacity_groups[0].links, ((0, 1),))
        changed_capacity = replace(
            degraded,
            topology=replace(
                degraded.topology,
                capacity_groups=(
                    replace(surviving_groups[0], capacity=2),
                    *surviving_groups[1:],
                ),
            ),
        )
        with self.assertRaisesRegex(ValueError, "group limits must match the source"):
            project_fabric_performance_profile(
                source, changed_capacity, profile, allow_removed_links=True
            )
        with self.assertRaisesRegex(TypeError, "must be a boolean"):
            project_fabric_performance_profile(
                source, degraded, profile, allow_removed_links=1
            )

    def test_projecting_rates_keeps_physical_links_and_surviving_shared_groups(self):
        source, _, profile = named_performance_case()
        old_order = (3, 1, 0, 2)
        devices = tuple(source.locations[rank] for rank in old_order)
        target = select_fabric_devices(source, devices)
        projected = project_fabric_performance_profile(source, target, profile)
        self.assertEqual(projected.topology, target.topology)
        self.assertEqual(projected.reduction, profile.reduction)
        self.assertEqual(projected.round_overhead_ns, profile.round_overhead_ns)
        expected_links = [
            LinkPerformance(
                old_order.index(link.source),
                old_order.index(link.target),
                link.startup_ns,
                link.bytes_per_second,
            )
            for link in profile.links
            if link.source in old_order and link.target in old_order
        ]
        self.assertEqual(projected.links, tuple(sorted(expected_links)))
        self.assertEqual(projected.groups, profile.groups)
        self.assertLess(len(target.topology.links), len(source.topology.links))
        named = fabric_performance_profile_document(target, projected)
        self.assertEqual(read_fabric_performance_profile(target, named), projected)

    def test_projection_drops_empty_group_but_keeps_partial_group_at_same_rate(self):
        source, _, profile = named_performance_case()
        target = select_fabric_devices(source, source.locations[:2][::-1])
        projected = project_fabric_performance_profile(source, target, profile)
        names = [group.name for group in projected.groups]
        self.assertEqual(names, ["left-uplink", "rack%2Fa/local"])
        self.assertEqual(len(projected.topology.capacity_groups[0].links), 1)
        self.assertEqual(
            projected.groups, tuple(g for g in profile.groups if g.name in names)
        )

    def test_projection_rejects_altered_targets_and_source_profiles(self):
        source, _, profile = named_performance_case()
        target = select_fabric_devices(source, source.locations[:2])
        old = target.topology.links[0]
        changed_link = Link(old.source, old.target, old.capacity, old.cost + 1)
        changed = replace(
            target,
            topology=replace(
                target.topology, links=(changed_link, *target.topology.links[1:])
            ),
        )
        unknown = replace(
            target, locations=(RankLocation("rack/a", "GPU8"), *target.locations[1:])
        )
        for candidate, other_profile, exception, message in (
            (target, None, TypeError, "require a PerformanceProfile"),
            (
                target,
                PerformanceProfile(Topology(1, ()), ()),
                ValueError,
                "profile must describe the same topology",
            ),
            (unknown, profile, ValueError, "GPU8.*absent"),
            (changed, profile, ValueError, "graph induced"),
        ):
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(exception, message),
            ):
                project_fabric_performance_profile(source, candidate, other_profile)

    def test_cli_binds_a_subset_using_the_complete_source_bundle(self):
        source, _, profile = named_performance_case()
        order = (4, 1, 2, 0)
        selected = select_fabric_devices(
            source, [source.locations[rank] for rank in order]
        )
        expected = project_fabric_performance_profile(source, selected, profile)
        named = fabric_performance_profile_document(source, profile)
        with TemporaryDirectory() as directory:
            origin = Path(directory) / "original.json"
            origin.write_text(
                json.dumps(composed_fabric_document(source)), encoding="utf-8"
            )
            input_profile = Path(directory) / "rates.json"
            input_profile.write_text(json.dumps(named), encoding="utf-8")
            bundle = json.dumps(composed_fabric_document(selected))
            result = command(
                "bind-fabric-profile",
                "-",
                input_profile,
                "--from-fabric",
                origin,
                stdin=bundle,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                read_performance_profile(json.loads(result.stdout)), expected
            )
            ordinary = command("bind-fabric-profile", "-", input_profile, stdin=bundle)
            self.assertEqual(ordinary.returncode, 2, ordinary.stderr)
            self.assertIn("unknown device", ordinary.stderr)
            conflicting = command(
                "bind-fabric-profile", "-", input_profile, "--from-fabric", "-"
            )
            self.assertEqual(conflicting.returncode, 2, conflicting.stderr)
            self.assertIn("only one input document", conflicting.stderr)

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
