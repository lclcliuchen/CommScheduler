import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from test_cli import command
from test_replan_prefix import prefix_fixture

from commscheduler import FabricHost, compose_fabric, composed_fabric_document, relabel_topology
from commscheduler.io import plan_document, topology_document


def _write(directory, name, document):
    file = directory / f"{name}.json"
    file.write_text(json.dumps(document), encoding="utf-8")
    return file


@unittest.skipUnless(find_spec("z3"), "exact prefix repair requires z3-solver")
class ReplanPrefixCliTests(unittest.TestCase):
    def test_cli_can_release_each_feasible_prefix_to_meet_the_callers_deadline(self):
        plan, target = prefix_fixture()
        with TemporaryDirectory() as folder:
            parent = Path(folder)
            original = _write(parent, "original", plan_document(plan))
            replacement = _write(parent, "replacement", topology_document(target))
            args = (
                "replan",
                original,
                replacement,
                "--exact-suffix",
                "--max-rounds",
                2,
                "--details",
            )
            rejected = command(*args)
            self.assertEqual(rejected.returncode, 2, rejected.stderr)
            result = command(*args, "--preserve-rounds", 1)
            self.assertEqual(result.returncode, 0, result.stderr)
            detail = json.loads(result.stdout)
            self.assertEqual(detail["preserved_rounds"], 1)
            self.assertEqual(len(detail["plan"]["rounds"]), 2)
            self.assertEqual(detail["optimality"]["suffix_transfers"], 1)

            automatic = command(*args, "--fit-prefix")
            self.assertEqual(automatic.returncode, 0, automatic.stderr)
            fitted = json.loads(automatic.stdout)
            self.assertEqual(fitted["preserved_rounds"], detail["preserved_rounds"])
            self.assertEqual(
                fitted["prefix_fit"],
                {"maximum_candidate": 2, "rejected": [[2, "round-budget"]]},
            )

    def test_named_fabric_cli_preserves_the_explicit_prefix_after_device_relabeling(
        self,
    ):
        plan, target = prefix_fixture()
        devices = ("GPU-rank0", "GPU-rank1", "GPU-rank2", "GPU-rank3")
        source = compose_fabric(
            (FabricHost("host", plan.topology, devices, devices[0]),)
        )
        update = compose_fabric(
            (
                FabricHost(
                    "host",
                    relabel_topology(target, (2, 0, 3, 1)),
                    tuple(devices[rank] for rank in (1, 3, 0, 2)),
                    devices[0],
                ),
            )
        )
        with TemporaryDirectory() as folder:
            parent = Path(folder)
            arguments = (
                "repair-fabric-plan",
                _write(parent, "original", plan_document(plan)),
                _write(parent, "source", composed_fabric_document(source)),
                _write(parent, "changed", composed_fabric_document(update)),
                "--exact-suffix",
                "--max-rounds",
                1,
                "--format",
                "details",
            )
            result = command(*arguments, "--preserve-rounds", 0)
            self.assertEqual(result.returncode, 0, result.stderr)
            detail = json.loads(result.stdout)
            self.assertEqual(detail["preserved_rounds"], 0)
            self.assertEqual(detail["rank_mapping"], [2, 0, 3, 1])
            self.assertEqual(detail["first_conflict"]["edge"], [3, 1])
            self.assertEqual(
                detail["plan"]["rounds"],
                [[{"kind": "transfer", "source": [2, 0], "target": [1, 0]}]],
            )

            automatic = command(*arguments, "--fit-prefix")
            self.assertEqual(automatic.returncode, 0, automatic.stderr)
            fitted = json.loads(automatic.stdout)
            self.assertEqual(fitted["plan"], detail["plan"])
            self.assertEqual(
                fitted["prefix_fit"],
                {"maximum_candidate": 1, "rejected": [[1, "round-budget"]]},
            )
