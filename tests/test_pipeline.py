import json
import subprocess
import sys
import unittest
from collections import Counter
from dataclasses import replace
from importlib.util import find_spec
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from commscheduler import (
    CapacityGroup,
    Link,
    PeriodicPlan,
    PipelinePlanningError,
    Request,
    Slot,
    Topology,
    Transfer,
    compile_pipeline,
    compile_plan,
    export_commscheduler_xml,
    materialize_pipeline,
    pad_custom_plan,
    pipeline_document,
    read_commscheduler_xml,
    read_pipeline,
    read_workload_schedule,
    replay_padded_message,
    replay_plan,
    validate_pipeline,
    validate_workload,
)
from commscheduler.exact import _ExactUnproved
from commscheduler.io import plan_document, read_plan


def chain(ranks=4, *, shared=True):
    links = tuple(Link(rank, rank + 1) for rank in range(ranks - 1))
    groups = (
        (CapacityGroup("shared-ends", 1, ((0, 1), (ranks - 2, ranks - 1))),)
        if shared
        else ()
    )
    topology = Topology(ranks, links, groups)
    return compile_plan(topology, Request("broadcast", 1, root=0))


def enumerate_chain(plan, interval, latency):
    """Close the chain copy fixture by directly checking overlapping launches."""
    topology = plan.topology
    edges = tuple((edge.source, edge.target) for edge in topology.links)
    capacities = {
        pair: edge.capacity for pair, edge in zip(edges, topology.links, strict=True)
    }
    launches = (latency + interval - 1) // interval + 1
    for positions in combinations(range(latency), len(edges)):
        sends = Counter(
            (launch * interval + offset, edge)
            for launch in range(launches)
            for offset, edge in zip(positions, edges, strict=True)
        )
        if any(load > capacities[edge] for (_, edge), load in sends.items()):
            continue
        if any(
            sum(sends[round_index, edge] for edge in group.links) > group.capacity
            for round_index in range(latency + launches * interval)
            for group in topology.capacity_groups
        ):
            continue
        return True
    return False


class PipelineValidatorTests(unittest.TestCase):
    def test_wire_format_rechecks_positions_and_rejects_other_formats(self):
        source = chain()
        witness = PeriodicPlan(source, 3, (0, 1, 2))
        document = pipeline_document(witness)
        self.assertEqual(read_pipeline(document), witness)
        with self.assertRaisesRegex(ValueError, "phase 0 exceeds shared capacity"):
            read_pipeline({**document, "interval": 2})
        with self.assertRaisesRegex(ValueError, "expected periodic plan format"):
            read_pipeline({**document, "format": "other"})

    def test_periodic_link_and_local_limits_include_other_instances(self):
        topology = Topology.preset("complete", 2)
        broadcast = compile_plan(topology, Request("broadcast", 2, root=0))
        with self.assertRaisesRegex(
            ValueError, "pipeline phase 0 exceeds capacity of link 0->1"
        ):
            validate_pipeline(PeriodicPlan(broadcast, 1, (0, 1)))
        topology = Topology.preset("complete", 2, capacity=2)
        reduced = compile_plan(topology, Request("reduce-scatter", 2))
        counts = Counter()
        offsets = []
        for step in reduced.rounds:
            for operation in step:
                if isinstance(operation, Transfer):
                    offsets.append(0)
                else:
                    counts[operation.target.rank] += 1
                    offsets.append(counts[operation.target.rank])
        periodic = PeriodicPlan(reduced, 1, tuple(offsets), max_reductions_per_rank=1)
        with self.assertRaisesRegex(
            ValueError, "pipeline phase 0 exceeds the reduction limit"
        ):
            validate_pipeline(periodic)

    def test_steady_state_catches_a_conflict_absent_from_one_instance(self):
        base = chain()
        witness = PeriodicPlan(base, 2, (0, 1, 2))
        with self.assertRaisesRegex(
            ValueError, "pipeline phase 0 exceeds shared capacity"
        ):
            validate_pipeline(witness)
        with self.assertRaisesRegex(ValueError, "reads unavailable"):
            validate_pipeline(replace(witness, positions=(0, 0, 2)))
        with self.assertRaisesRegex(ValueError, "wrong number of placements"):
            validate_pipeline(replace(witness, positions=(0,)))
        with self.assertRaisesRegex(ValueError, "exceeds its work budget"):
            validate_pipeline(witness, max_work_items=1)

    def test_repeated_job_expansion_checks_bounds_and_physical_placement(self):
        witness = PeriodicPlan(chain(shared=False), 1, (0, 1, 2))
        self.assertEqual(validate_pipeline(witness).latency, 3)
        materialized = materialize_pipeline(witness, 4)
        self.assertEqual(
            materialized.placements, ((0, 1, 2), (1, 2, 3), (2, 3, 4), (3, 4, 5))
        )
        self.assertEqual(validate_workload(materialized).schedule.rounds, 6)
        self.assertEqual(
            replay_plan(materialized.plan, ((7, 11, 13, 17), (), (), ())).values,
            ((7, 11, 13, 17),) * 4,
        )
        with self.assertRaisesRegex(ValueError, "instance count"):
            materialize_pipeline(witness, 0)
        with self.assertRaisesRegex(ValueError, "expansion exceeds its work budget"):
            materialize_pipeline(witness, 1000000)


@unittest.skipUnless(find_spec("z3"), "exact pipeline planning requires z3-solver")
class ExactPipelineTests(unittest.TestCase):
    def test_cli_plans_reproves_and_expands_a_periodic_broadcast(self):
        def run(*args):
            result = subprocess.run(
                [sys.executable, "-m", "commscheduler", *args],
                check=True,
                text=True,
                capture_output=True,
            )
            return result.stdout

        example = (
            Path(__file__).resolve().parents[1]
            / "examples/pipeline-shared-ends-topology.json"
        )
        with TemporaryDirectory() as folder:
            source_path = Path(folder) / "source.json"
            pipeline_path = Path(folder) / "pipeline.json"
            run(
                "plan",
                "broadcast",
                "--root",
                "0",
                "--topology",
                str(example),
                "-o",
                str(source_path),
            )
            source = read_plan(json.loads(source_path.read_text()))
            self.assertEqual(source, chain())
            run(
                "plan-pipeline",
                str(source_path),
                "--max-interval",
                "3",
                "--max-latency",
                "4",
                "-o",
                str(pipeline_path),
            )
            report = json.loads(
                run(
                    "check-pipeline", str(pipeline_path), "--reprove-timeout-ms", "2000"
                )
            )
            self.assertEqual(
                (report["minimum_interval"], report["minimum_latency"]), (2, 4)
            )
            schedule = read_plan(
                json.loads(
                    run("expand-pipeline", str(pipeline_path), "--instances", "3")
                )
            )
            self.assertEqual(len(schedule.rounds), 8)
            self.assertEqual(
                replay_plan(schedule, ((1, 3, 5), (), (), ())).values, ((1, 3, 5),) * 4
            )
            witness = read_workload_schedule(
                json.loads(
                    run(
                        "expand-pipeline",
                        str(pipeline_path),
                        "--instances",
                        "3",
                        "--format",
                        "witness",
                    )
                )
            )
            self.assertEqual(witness.plan, schedule)
            self.assertEqual(plan_document(witness.jobs[0].plan), plan_document(source))

    def test_joint_phase_placement_trades_delay_for_launch_cadence(self):
        base = chain()
        self.assertFalse(enumerate_chain(base, 2, 3))
        self.assertTrue(enumerate_chain(base, 3, 3))
        short = compile_pipeline(base, max_interval=3, max_latency=3)
        self.assertEqual((short.interval, validate_pipeline(short).latency), (3, 3))
        self.assertFalse(enumerate_chain(base, 1, 4))
        self.assertTrue(enumerate_chain(base, 2, 4))
        long = compile_pipeline(base, max_interval=3, max_latency=4)
        stats = validate_pipeline(long)
        self.assertEqual((stats.interval, stats.latency), (2, 4))
        self.assertEqual(stats.capacity_group_peaks, (("shared-ends", 1),))

        expanded = materialize_pipeline(long, 3)
        self.assertEqual(validate_workload(expanded).schedule.rounds, 8)
        padded = pad_custom_plan(expanded.plan)
        xml = read_commscheduler_xml(export_commscheduler_xml(padded.plan))
        result = replay_padded_message(
            padded.layout, xml, ((2, 3, 5, 7, 11, 13), (), (), ()), elements_per_chunk=2
        )
        self.assertEqual(result.values, ((2, 3, 5, 7, 11, 13),) * 4)
        self.assertEqual(
            result.origins, (tuple((Slot(0, index),) for index in range(6)),) * 4
        )

    def test_interval_feasibility_is_non_monotone(self):
        base = chain(5)
        self.assertTrue(enumerate_chain(base, 2, 4))
        self.assertFalse(enumerate_chain(base, 3, 4))
        self.assertTrue(enumerate_chain(base, 4, 4))
        periodic = compile_pipeline(base, max_interval=4, max_latency=4)
        self.assertEqual((periodic.interval, periodic.positions), (2, (0, 1, 2, 3)))
        with self.assertRaisesRegex(ValueError, "exceeds shared capacity"):
            validate_pipeline(replace(periodic, interval=3))

    def test_local_reduction_budget_applies_across_launches(self):
        base = compile_plan(
            Topology.preset("complete", 2, capacity=2), Request("reduce-scatter", 2)
        )
        unrestricted = compile_pipeline(base, max_interval=2, max_latency=2)
        self.assertEqual(
            validate_pipeline(unrestricted).peak_reductions_per_rank, (2, 2)
        )
        with self.assertRaisesRegex(ValueError, "exceeds the reduction limit"):
            validate_pipeline(replace(unrestricted, max_reductions_per_rank=1))
        limited = compile_pipeline(
            base, max_interval=3, max_latency=4, max_reductions_per_rank=1
        )
        self.assertEqual((limited.interval, validate_pipeline(limited).latency), (2, 3))
        expanded = materialize_pipeline(limited, 2)
        self.assertEqual(
            replay_plan(
                expanded.plan,
                (
                    (1, 2, 3, 4, 11, 12, 13, 14),
                    (101, 102, 103, 104, 111, 112, 113, 114),
                ),
            ).values,
            ((102, 104, 122, 124), (106, 108, 126, 128)),
        )

    def test_local_alias_and_limit_diagnostics(self):
        local = compile_plan(Topology(1, ()), Request("allreduce", 1))
        witness = compile_pipeline(local, max_interval=1, max_latency=0)
        self.assertEqual(
            (witness.interval, witness.positions, validate_pipeline(witness).latency),
            (1, (), 0),
        )
        self.assertEqual(
            replay_plan(materialize_pipeline(witness, 3).plan, ((89, 97, 101),)).values,
            ((89, 97, 101),),
        )
        with self.assertRaisesRegex(PipelinePlanningError, "needs at least 3 rounds"):
            compile_pipeline(chain(), max_interval=2, max_latency=2)
        with self.assertRaises(PipelinePlanningError) as impossible:
            compile_pipeline(chain(), max_interval=2, max_latency=3)
        self.assertEqual(impossible.exception.reason, "infeasible")
        with self.assertRaises(PipelinePlanningError) as small:
            compile_pipeline(chain(), max_interval=2, max_latency=3, max_work_items=1)
        self.assertEqual(small.exception.reason, "work-limit")
        with (
            patch(
                "commscheduler.pipeline._PeriodicEncoding.witness",
                side_effect=_ExactUnproved("timeout", "expired"),
            ),
            self.assertRaises(PipelinePlanningError) as timed,
        ):
            compile_pipeline(chain(), max_interval=2, max_latency=4)
        self.assertEqual(timed.exception.reason, "timeout")
