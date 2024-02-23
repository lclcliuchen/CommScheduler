# Licensed under the MIT License.

import json
import unittest
from copy import deepcopy
from dataclasses import replace

from msccl.model import CustomRequest, Link, Request, Slot, Topology
from msccl.performance import LinkPerformance, PerformanceProfile, estimate_plan_cost
from msccl.planner import compile_plan
from msccl.replay import replay_plan
from msccl.robust_portfolio import select_variant_portfolio
from msccl.variant_deployment import (
    build_variant_deployment,
    read_variant_deployment,
    resolve_variant_deployment,
    variant_deployment_document,
)


def profile(topology, starts):
    return PerformanceProfile(
        topology,
        tuple(
            LinkPerformance(link.source, link.target, start, 1_000_000_000)
            for link, start in zip(topology.links, starts, strict=True)
        ),
    )


class VariantDeploymentTest(unittest.TestCase):
    def setUp(self):
        direct = Topology(2, (Link(0, 1),))
        reverse = Topology(2, (Link(0, 1), Link(1, 0)))
        self.call = dict(count=3, element_bytes=2)
        self.profiles = {
            "west": profile(reverse, (4, 0)),
            "east": profile(direct, (1,)),
        }
        plan = compile_plan(direct, Request("broadcast", 1, 0))
        selection = select_variant_portfolio(
            {"direct": plan}, self.profiles, max_plans=1, **self.call
        )
        self.deployment = build_variant_deployment(
            selection, self.profiles, **self.call
        )
        self.document = variant_deployment_document(self.deployment)

    def test_round_trip_rebinds_one_resident_schedule_to_both_fabrics(self):
        document = json.loads(json.dumps(self.document))
        document["routes"].reverse()
        decoded = read_variant_deployment(document)
        self.assertEqual(decoded, self.deployment)
        self.assertEqual(variant_deployment_document(decoded), self.document)
        self.assertEqual(len(decoded.plans), 1)
        for name, duration in (("east", 7), ("west", 10)):
            active = self.profiles[name]
            route = resolve_variant_deployment(decoded, name, active, **self.call)
            self.assertEqual(route.plan.topology, active.topology)
            self.assertEqual(route.duration_ns, duration)
            self.assertEqual(
                replay_plan(route.plan, ((15,), ())).values, ((15,), (15,))
            )

    def test_same_cost_with_a_changed_unused_link_fails_profile_identity(self):
        west = self.profiles["west"]
        old = resolve_variant_deployment(self.deployment, "west", west, **self.call)
        changed = replace(
            west, links=(west.links[0], replace(west.links[1], startup_ns=909))
        )
        self.assertEqual(
            estimate_plan_cost(old.plan, changed, **self.call).duration_ns,
            old.duration_ns,
        )
        with self.assertRaisesRegex(ValueError, "differs from its deployment digest"):
            resolve_variant_deployment(self.deployment, "west", changed, **self.call)
        with self.assertRaisesRegex(ValueError, "no deployment route"):
            resolve_variant_deployment(self.deployment, "new-fabric", west, **self.call)
        with self.assertRaisesRegex(ValueError, "active call differs"):
            resolve_variant_deployment(
                self.deployment, "west", west, count=6, element_bytes=1
            )

    def test_validates_saved_plan_digests_and_runtime_quotes(self):
        changed = deepcopy(self.document)
        changed["plans"][0]["plan"]["outputs"][1][0] = 8
        with self.assertRaisesRegex(ValueError, "different digest"):
            read_variant_deployment(changed)
        changed = deepcopy(self.document)
        changed["plans"][0]["plan"]["topology"]["ranks"] = 100_000
        with self.assertRaisesRegex(ValueError, "output rows for every rank"):
            read_variant_deployment(changed)
        changed = deepcopy(self.document)
        changed["routes"][0]["candidate"] = "unknown"
        with self.assertRaisesRegex(ValueError, "unknown deployment plan"):
            read_variant_deployment(changed)
        changed = deepcopy(self.document)
        changed["routes"][0]["profile_sha256"] = "empty"
        with self.assertRaisesRegex(ValueError, "invalid profile digest"):
            read_variant_deployment(changed)
        changed = deepcopy(self.document)
        changed["routes"][0]["duration_ns"] = 8
        deployment = read_variant_deployment(changed)
        with self.assertRaisesRegex(ValueError, "differs from the current estimate"):
            resolve_variant_deployment(
                deployment, "east", self.profiles["east"], **self.call
            )
        with self.assertRaisesRegex(ValueError, "budget of 5 work items"):
            read_variant_deployment(self.document, max_work_items=5)

    def test_custom_call_retains_elements_per_chunk_contract(self):
        direct = Topology(2, (Link(0, 1),))
        request = CustomRequest((1, 0), ((), ((Slot(0, 0),),)))
        profiles = {"active": profile(direct, (2,))}
        call = dict(elements_per_chunk=2, element_bytes=2)
        plans = {"move": compile_plan(direct, request)}
        selection = select_variant_portfolio(plans, profiles, max_plans=1, **call)
        deployment = read_variant_deployment(
            variant_deployment_document(
                build_variant_deployment(selection, profiles, **call)
            )
        )
        resolved = resolve_variant_deployment(
            deployment, "active", profiles["active"], **call
        )
        self.assertIsNone(deployment.count)
        self.assertEqual(resolved.duration_ns, 6)
        self.assertEqual(replay_plan(resolved.plan, ((6,), ())).values, ((), (6,)))


if __name__ == "__main__":
    unittest.main()
