import json
import subprocess
import sys
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from commscheduler import (
    CapacityGroup,
    Link,
    PipelinePlanningError,
    Request,
    Topology,
    compile_pipeline,
    compile_plan,
    materialize_pipeline,
    pipeline_document,
    read_pipeline,
    replay_plan,
    synthesize_pipeline,
    validate_pipeline,
)
from commscheduler.exact import _ExactUnproved


def alternate_path_topology():
    return Topology(
        4,
        (Link(0, 1), Link(0, 2, cost=2), Link(1, 3), Link(2, 3, cost=2)),
        (CapacityGroup("relay-one", 1, ((0, 1), (1, 3))),),
    )


@unittest.skipUnless(find_spec("z3"), "joint pipeline synthesis requires z3-solver")
class JointPipelineTests(unittest.TestCase):
    def test_cli_synthesizes_and_replays_an_alternate_route(self):
        example = (
            Path(__file__).resolve().parents[1]
            / "examples/pipeline-alternate-relay-topology.json"
        )
        with TemporaryDirectory() as folder:
            witness = Path(folder) / "joint.json"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "commscheduler",
                    "solve-pipeline",
                    "--collective",
                    "broadcast",
                    "--root",
                    "0",
                    "--topology",
                    str(example),
                    "--max-interval",
                    "2",
                    "--max-latency",
                    "2",
                    "-o",
                    str(witness),
                ],
                check=True,
                text=True,
                capture_output=True,
            )
            result = read_pipeline(json.loads(witness.read_text()))
            expanded = materialize_pipeline(result, 3)
            self.assertEqual(
                (result.interval, result.routing, len(expanded.plan.rounds)),
                (1, "joint", 4),
            )
            self.assertEqual(result.plan.topology, alternate_path_topology())

    def test_alternate_route_avoids_a_per_period_capacity_bottleneck(self):
        topology = alternate_path_topology()
        request = Request("broadcast", 1, root=0)
        source = compile_plan(topology, request)
        fixed = compile_pipeline(source, max_interval=2, max_latency=2)
        self.assertEqual((fixed.interval, source.rounds[-1][0].source.rank), (2, 1))
        joint = synthesize_pipeline(topology, request, max_interval=2, max_latency=2)
        last_hop = next(op for op in joint.plan.rounds[-1] if op.target.rank == 3)
        self.assertEqual((joint.interval, last_hop.source.rank), (1, 2))
        self.assertEqual(validate_pipeline(joint).latency, 2)
        fixed_batch = materialize_pipeline(fixed, 3)
        joint_batch = materialize_pipeline(joint, 3)
        self.assertEqual(
            (len(fixed_batch.plan.rounds), len(joint_batch.plan.rounds)), (6, 4)
        )
        self.assertEqual(
            replay_plan(joint_batch.plan, ((7, 13, 19), (), (), ())).values,
            ((7, 13, 19),) * 4,
        )
        self.assertEqual(read_pipeline(pipeline_document(joint)), joint)
        with self.assertRaisesRegex(
            ValueError, "cannot preserve source round barriers"
        ):
            replace(joint, preserve_rounds=True)

    def test_minimum_cadence_needs_delay_on_shared_first_and_last_hops(self):
        topology = Topology(
            4,
            (Link(0, 1), Link(1, 2), Link(2, 3)),
            (CapacityGroup("shared-ends", 1, ((0, 1), (2, 3))),),
        )
        request = Request("broadcast", 1, root=0)
        short = synthesize_pipeline(topology, request, max_interval=3, max_latency=3)
        long = synthesize_pipeline(topology, request, max_interval=3, max_latency=4)
        self.assertEqual((short.interval, short.positions), (3, (0, 1, 2)))
        self.assertEqual((long.interval, long.positions[-1]), (2, 3))
        with self.assertRaises(PipelinePlanningError) as blocked:
            synthesize_pipeline(topology, request, max_interval=2, max_latency=3)
        self.assertEqual(blocked.exception.reason, "infeasible")

    def test_reductions_include_original_contributions_and_residue_limits(self):
        topology = Topology.preset("complete", 2, capacity=2)
        request = Request("reduce-scatter", 2)
        pipeline = synthesize_pipeline(
            topology, request, max_interval=2, max_latency=3, max_reductions_per_rank=1
        )
        self.assertEqual(
            (pipeline.interval, validate_pipeline(pipeline).latency), (2, 3)
        )
        self.assertEqual(
            replay_plan(
                materialize_pipeline(pipeline, 1).plan, ((1, 2, 3, 4), (10, 20, 30, 40))
            ).values,
            ((11, 22), (33, 44)),
        )
        with self.assertRaises(PipelinePlanningError) as excluded:
            synthesize_pipeline(
                topology,
                request,
                max_interval=1,
                max_latency=3,
                max_reductions_per_rank=1,
            )
        self.assertEqual(excluded.exception.reason, "infeasible")

    def test_local_alias_unreachable_routes_and_model_limits(self):
        local = synthesize_pipeline(
            Topology(1, ()), Request("allreduce", 1), max_interval=1, max_latency=0
        )
        self.assertEqual(
            (local.routing, local.interval, local.positions), ("joint", 1, ())
        )
        with self.assertRaisesRegex(PipelinePlanningError, "cannot reach"):
            synthesize_pipeline(
                Topology(2, ()), Request("allreduce", 1), max_interval=1, max_latency=3
            )
        topology = alternate_path_topology()
        with self.assertRaisesRegex(PipelinePlanningError, "requires at least"):
            synthesize_pipeline(
                topology, Request("broadcast", 1, root=0), max_interval=1, max_latency=1
            )
        with (
            patch("commscheduler.pipeline_joint.exact._MAX_MODEL_TERMS", 40),
            self.assertRaises(PipelinePlanningError) as limited,
        ):
            synthesize_pipeline(
                topology, Request("broadcast", 1, root=0), max_interval=1, max_latency=2
            )
        self.assertEqual(limited.exception.reason, "model-limit")
        with (
            patch(
                "commscheduler.pipeline_joint._PeriodicRouteEncoding.witness",
                side_effect=_ExactUnproved("timeout", "expired"),
            ),
            self.assertRaises(PipelinePlanningError) as timed,
        ):
            synthesize_pipeline(
                topology, Request("broadcast", 1, root=0), max_interval=1, max_latency=2
            )
        self.assertEqual(timed.exception.reason, "timeout")

    def test_reproof_respects_the_declared_route_scope(self):
        topology = alternate_path_topology()
        source = compile_plan(topology, Request("broadcast", 1, root=0))
        fixed = compile_pipeline(source, max_interval=2, max_latency=2)
        with TemporaryDirectory() as folder:
            witness = Path(folder) / "route.json"
            witness.write_text(
                json.dumps(pipeline_document(replace(fixed, routing="joint")))
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "commscheduler",
                    "check-pipeline",
                    str(witness),
                    "--reprove-timeout-ms",
                    "2000",
                ],
                check=True,
                text=True,
                capture_output=True,
            )
            report = json.loads(proc.stdout)
            self.assertEqual(
                (report["routing"], report["interval"], report["minimum_interval"]),
                ("joint", 2, 1),
            )
