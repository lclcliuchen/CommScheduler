import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from test_cli import command

from commscheduler import (
    FabricHost,
    FabricPlanMigration,
    Plan,
    Request,
    Slot,
    Transfer,
    compose_fabric,
    composed_fabric_document,
    export_commscheduler_xml,
    parse_nvidia_peer_access,
    parse_nvidia_smi_topology,
    read_commscheduler_xml,
    repair_fabric_plan,
    replay_plan,
    restrict_nvidia_peer_access,
    verify_runtime_replay,
)
from commscheduler.io import plan_document

_FIXTURE = Path(__file__).resolve().parents[1] / "examples/fabric-two-hosts"


def _prepared():
    capture = parse_nvidia_smi_topology(
        (_FIXTURE / "right.txt").read_text(encoding="utf-8")
    )
    peer_access = parse_nvidia_peer_access(
        (_FIXTURE / "right-peer-access.txt").read_text(encoding="utf-8")
    )
    reassigned = capture.select_devices(("GPU1", "GPU7", "GPU4"))
    updated = restrict_nvidia_peer_access(reassigned, (peer_access,))
    old = compose_fabric(
        (FabricHost("host", capture.topology, capture.gpu_labels, "GPU7"),)
    )
    new = compose_fabric(
        (FabricHost("host", updated.topology, updated.gpu_labels, "GPU7"),)
    )
    plan = Plan(
        old.topology,
        Request("allgather", 1),
        (
            (
                Transfer(Slot(0, 0), Slot(1, 1)),
                Transfer(Slot(1, 0), Slot(2, 1)),
                Transfer(Slot(2, 0), Slot(1, 2)),
            ),
            (
                Transfer(Slot(0, 0), Slot(2, 2)),
                Transfer(Slot(1, 0), Slot(0, 1)),
                Transfer(Slot(2, 0), Slot(0, 2)),
            ),
        ),
        ((0, 1, 2), (1, 0, 2), (2, 1, 0)),
    )
    return plan, old, new


class FabricRepairTests(unittest.TestCase):
    def test_cli_reports_the_physical_mapping_and_packs_inputs_for_repaired_schedule(
        self,
    ):
        plan, source, target = _prepared()
        with TemporaryDirectory() as directory:
            paths = [
                Path(directory) / f"{name}.json"
                for name in ("plan", "source", "target", "data")
            ]
            inputs = ((11, 12), (21, 22), (31, 32))
            for path, content in zip(
                paths,
                (
                    plan_document(plan),
                    composed_fabric_document(source),
                    composed_fabric_document(target),
                    inputs,
                ),
                strict=True,
            ):
                path.write_text(json.dumps(content), encoding="utf-8")
            flags = ("repair-fabric-plan", *paths[:3])
            result = command(*flags, "--format", "details")
            self.assertEqual(result.returncode, 0, result.stderr)
            details = json.loads(result.stdout)
            self.assertEqual(details["rank_mapping"], [1, 2, 0])
            self.assertEqual(details["preserved_rounds"], 1)
            self.assertEqual(details["first_conflict"]["edge"], [1, 0])
            packed = command(
                *flags,
                "--format",
                "inputs",
                "--inputs",
                paths[-1],
                "--elements-per-chunk",
                2,
            )
            self.assertEqual(packed.returncode, 0, packed.stderr)
            self.assertEqual(json.loads(packed.stdout), [[31, 32], [11, 12], [21, 22]])
            rejected = command(*flags, "--format", "inputs")
            self.assertEqual(rejected.returncode, 2, rejected.stderr)
            self.assertIn("--format inputs requires --inputs", rejected.stderr)

    def test_reranks_repairs_and_restores_the_original_replay_layout(self):
        original, source, target = _prepared()
        repaired = repair_fabric_plan(original, source, target)
        self.assertEqual(repaired.mode, "repaired")
        self.assertEqual(repaired.rank_mapping, (1, 2, 0))
        self.assertEqual(repaired.preserved_rounds, 1)
        self.assertEqual(
            repaired.plan.rounds[0],
            (
                Transfer(Slot(1, 0), Slot(2, 1)),
                Transfer(Slot(2, 0), Slot(0, 1)),
                Transfer(Slot(0, 0), Slot(2, 2)),
            ),
        )
        self.assertEqual(repaired.first_conflict.edge, (1, 0))
        self.assertEqual(repaired.first_conflict.reason, "missing-link")
        self.assertEqual(repaired.plan.topology, target.topology)
        mapped = FabricPlanMigration(repaired.plan, repaired.rank_mapping)
        data = ((11, 12), (21, 22), (31, 32))
        runtime = read_commscheduler_xml(export_commscheduler_xml(repaired.plan, inplace=True))
        checked = verify_runtime_replay(
            repaired.plan,
            runtime,
            mapped.pack_inputs(data, elements_per_chunk=2),
            dtype="int32",
            elements_per_chunk=2,
        )
        restored = mapped.restore_replay(checked.runtime)
        expected = replay_plan(original, data, dtype="int32", elements_per_chunk=2)
        self.assertEqual(restored.values, expected.values)
        self.assertEqual(restored.origins, expected.origins)

    @unittest.skipUnless(find_spec("z3"), "exact suffix repair requires z3-solver")
    def test_exact_repair_uses_copies_from_the_preserved_prefix(self):
        plan, source, target = _prepared()
        exact = repair_fabric_plan(
            plan, source, target, exact_suffix=True, max_extra_transfers=0, max_rounds=3
        )
        self.assertEqual(
            (exact.mode, exact.preserved_rounds, exact.extra_transfers),
            ("optimized", 1, 0),
        )
        self.assertEqual(exact.optimality.suffix_transfers, 3)
        self.assertEqual(exact.rank_mapping, (1, 2, 0))
        self.assertEqual(len(exact.plan.rounds), 3)

    def test_same_graph_relabels_by_devices_and_rejects_a_missing_device(self):
        plan, original, _ = _prepared()
        reshuffled = compose_fabric(
            (FabricHost("host", original.topology, ("GPU1", "GPU7", "GPU4"), "GPU7"),)
        )
        reordered = repair_fabric_plan(plan, original, reshuffled)
        self.assertEqual(reordered.mode, "relabeled")
        self.assertEqual(reordered.preserved_rounds, len(plan.rounds))
        self.assertEqual(reordered.rank_mapping, (1, 2, 0))
        unchanged = repair_fabric_plan(plan, original, original)
        self.assertEqual(
            (unchanged.mode, unchanged.rank_mapping), ("unchanged", (0, 1, 2))
        )
        changed = compose_fabric(
            (FabricHost("other", original.topology, ("GPU1", "GPU7", "GPU4"), "GPU7"),)
        )
        with self.assertRaisesRegex(ValueError, "same device locations"):
            repair_fabric_plan(plan, original, changed)
