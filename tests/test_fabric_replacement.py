import unittest
from dataclasses import replace
from importlib.util import find_spec

from msccl import (
    CustomRequest,
    FabricCapacityGroup,
    FabricHost,
    FabricLink,
    FabricPlanMigration,
    Link,
    Plan,
    RankLocation,
    Request,
    Slot,
    Topology,
    Transfer,
    compose_fabric,
    export_msccl_xml,
    migrate_fabric_plan,
    read_msccl_xml,
    repair_fabric_plan,
    verify_runtime_replay,
)

ROOT = RankLocation("left", "GPU-root")
LOCAL = RankLocation("left", "GPU-local")
RELAY = RankLocation("right", "GPU-relay")
RETIRED = RankLocation("right", "GPU-retired")
SPARE = RankLocation("right", "GPU-spare")


def spare_fixture():
    source = compose_fabric(
        (
            FabricHost(
                "left",
                Topology(2, (Link(0, 1),)),
                (ROOT.device, LOCAL.device),
                ROOT.device,
            ),
            FabricHost(
                "right", Topology(2, ()), (RELAY.device, RETIRED.device), RELAY.device
            ),
        ),
        (FabricLink(ROOT, RELAY), FabricLink(ROOT, RETIRED)),
        (FabricCapacityGroup("shared-egress", 1, ((ROOT, RELAY), (ROOT, RETIRED))),),
    )
    target = compose_fabric(
        (
            FabricHost(
                "right",
                Topology(2, (Link(1, 0),)),
                (SPARE.device, RELAY.device),
                RELAY.device,
            ),
            FabricHost(
                "left",
                Topology(2, (Link(1, 0),)),
                (LOCAL.device, ROOT.device),
                ROOT.device,
            ),
        ),
        (FabricLink(ROOT, RELAY),),
        (FabricCapacityGroup("shared-egress", 1, ((ROOT, RELAY),)),),
    )
    plan = Plan(
        source.topology,
        Request("broadcast", 2, root=0),
        (
            (Transfer(Slot(0, 0), Slot(1, 0)), Transfer(Slot(0, 0), Slot(2, 0))),
            (Transfer(Slot(0, 1), Slot(1, 1)), Transfer(Slot(0, 0), Slot(3, 0))),
            (Transfer(Slot(0, 1), Slot(2, 1)),),
            (Transfer(Slot(0, 1), Slot(3, 1)),),
        ),
        ((0, 1),) * 4,
    )
    return plan, source, target


class FabricReplacementTests(unittest.TestCase):
    def test_equivalent_spare_keeps_source_order_and_preserves_the_whole_plan(self):
        plan, source, _ = spare_fixture()
        equivalent = replace(source, locations=(*source.locations[:3], SPARE))
        with self.assertRaisesRegex(ValueError, "same device locations"):
            migrate_fabric_plan(plan, source, equivalent)
        binding = ((RETIRED, SPARE),)
        moved = migrate_fabric_plan(
            plan, source, equivalent, replacements=iter(binding)
        )
        self.assertEqual(moved.plan, plan)
        self.assertEqual(moved.source_to_target, (0, 1, 2, 3))
        repaired = repair_fabric_plan(plan, source, equivalent, replacements=binding)
        self.assertEqual(repaired.plan, plan)
        self.assertEqual(repaired.preserved_rounds, 4)

    @unittest.skipUnless(find_spec("z3"), "exact suffix repair requires z3-solver")
    def test_replacement_repairs_onto_a_new_relay_and_moves_the_broadcast_root(self):
        plan, source, target = spare_fixture()
        repaired = repair_fabric_plan(
            plan,
            source,
            target,
            replacements=((RETIRED, SPARE),),
            exact_suffix=True,
            max_rounds=3,
            max_extra_transfers=0,
        )
        self.assertEqual(repaired.rank_mapping, (3, 2, 1, 0))
        self.assertEqual(repaired.plan.request.root, 3)
        self.assertEqual(repaired.preserved_rounds, 1)
        self.assertEqual(repaired.first_conflict.edge, (3, 0))
        self.assertEqual(repaired.optimality.suffix_transfers, 4)
        self.assertEqual(len(repaired.plan.rounds), 3)
        spare_receives = [
            operation.source.rank
            for round_ in repaired.plan.rounds
            for operation in round_
            if operation.target.rank == 0
        ]
        self.assertEqual(spare_receives, [1, 1])
        migration = FabricPlanMigration(repaired.plan, repaired.rank_mapping)
        values = (11, -4, 37, -26)
        packed = migration.pack_inputs((values, (), (), ()), elements_per_chunk=2)
        self.assertEqual(packed, ((), (), (), values))
        with self.assertRaisesRegex(ValueError, "fixed root"):
            export_msccl_xml(repaired.plan)
        explicit = replace(
            repaired.plan,
            request=CustomRequest((0, 0, 0, 2), (((Slot(3, 0),), (Slot(3, 1),)),) * 4),
        )
        program = read_msccl_xml(export_msccl_xml(explicit))
        replayed = verify_runtime_replay(
            explicit, program, packed, dtype="int32", elements_per_chunk=2
        )
        restored = migration.restore_replay(replayed.runtime)
        self.assertEqual(restored.values, (values,) * 4)
        self.assertEqual(
            restored.origins, (tuple((Slot(0, at),) for at in range(4)),) * 4
        )

    def test_every_changed_location_must_be_paired_once_and_survivors_stay_fixed(self):
        plan, source, _ = spare_fixture()
        alternative = RankLocation("left", "GPU-new-local")
        target = replace(source, locations=(ROOT, alternative, RELAY, SPARE))
        invalid = (
            (((RETIRED, SPARE),), ValueError, "cover all departed and added devices"),
            (((ROOT, SPARE),), ValueError, "source must name a departed"),
            (((RETIRED, RELAY),), ValueError, "destination must name an added"),
            (((RETIRED, SPARE), (RETIRED, alternative)), ValueError, "only once"),
            (((RETIRED, SPARE), (LOCAL, SPARE)), ValueError, "only once"),
            (((RETIRED, "GPU-spare"),), TypeError, "two RankLocation"),
        )
        for replacements, error, match in invalid:
            with (
                self.subTest(replacements=replacements),
                self.assertRaisesRegex(error, match),
            ):
                migrate_fabric_plan(plan, source, target, replacements=replacements)
        self.assertEqual(
            migrate_fabric_plan(
                plan,
                source,
                target,
                replacements=((RETIRED, SPARE), (LOCAL, alternative)),
            ).plan,
            plan,
        )
