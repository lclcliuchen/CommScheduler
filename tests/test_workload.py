import json
import subprocess
import sys
import unittest
from collections import Counter
from dataclasses import replace
from importlib.util import find_spec
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from commscheduler import (
    CapacityGroup,
    CatalogQuery,
    Request,
    Slot,
    Topology,
    Transfer,
    WorkloadJob,
    WorkloadPlanningError,
    compile_plan,
    compile_workload,
    export_commscheduler_xml,
    place_workload,
    read_commscheduler_xml,
    read_workload_jobs,
    read_workload_schedule,
    replay_plan,
    replay_runtime_message,
    validate_workload,
    workload_schedule_document,
)
from commscheduler.exact import _ExactUnproved
from commscheduler.io import plan_document, read_plan, topology_document

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _mixed_jobs():
    topology = Topology.preset("complete", 2)
    scatter = compile_plan(topology, Request("reduce-scatter", 1))
    gather = compile_plan(topology, Request("allgather", 1))
    return WorkloadJob("gradients", scatter, deadline=2), WorkloadJob(
        "parameters", gather, release=1, deadline=2
    )


def _broadcast_jobs(*, shared=True):
    topology = Topology.preset("line", 3)
    if shared:
        topology = replace(
            topology,
            capacity_groups=(CapacityGroup("middle-egress", 1, ((1, 0), (1, 2))),),
        )
    return tuple(
        WorkloadJob(name, compile_plan(topology, Request("broadcast", 1, root)))
        for name, root in (("left", 0), ("right", 2))
    )


def enumerate_workload(jobs, horizon, reduction_limit=None):
    """Enumerate tiny workload timelines with isolated slot state per job."""
    topology = jobs[0].plan.topology
    links = {(edge.source, edge.target): edge.capacity for edge in topology.links}
    events = [
        (job_index, phase, operation)
        for job_index, job in enumerate(jobs)
        for phase, operations in enumerate(job.plan.rounds)
        for operation in operations
    ]
    windows = [
        range(
            jobs[index].release,
            min(
                horizon,
                horizon if jobs[index].deadline is None else jobs[index].deadline,
            ),
        )
        for index, _, _ in events
    ]
    if any(job.release > horizon for job in jobs):
        return False
    for assignment in product(*windows):
        paths = list(zip(assignment, events, strict=True))
        initial = [
            {
                Slot(rank, lane)
                for rank in range(topology.ranks)
                for lane in range(job.plan.request.input_count(topology.ranks, rank))
            }
            for job in jobs
        ]
        valid = True
        for step in range(horizon):
            pending = [set() for _ in jobs]
            sends, sums = Counter(), Counter()
            for assigned, (job_index, phase, operation) in paths:
                if assigned != step:
                    continue
                if jobs[job_index].preserve_rounds and any(
                    earlier >= assigned and other == job_index and original < phase
                    for earlier, (other, original, _) in paths
                ):
                    valid = False
                if isinstance(operation, Transfer):
                    sends[operation.source.rank, operation.target.rank] += 1
                    operands = (operation.source,)
                else:
                    sums[operation.target.rank] += 1
                    operands = operation.sources
                if not set(operands) <= initial[job_index]:
                    valid = False
                pending[job_index].add(operation.target)
            if any(sends[edge] > capacity for edge, capacity in links.items()) or any(
                sum(sends[edge] for edge in group.links) > group.capacity
                for group in topology.capacity_groups
            ):
                valid = False
            if reduction_limit is not None and any(
                load > reduction_limit for load in sums.values()
            ):
                valid = False
            if not valid:
                break
            for rank_state, writes in zip(initial, pending, strict=True):
                rank_state.update(writes)
        if valid:
            return True
    return False


class PlacedWorkloadTests(unittest.TestCase):
    def test_manifest_accepts_fixed_plans_and_rejects_ambiguous_routes(self):
        job = _mixed_jobs()[0]
        manifest = {
            "format": "commscheduler.workload/v2",
            "topology": topology_document(job.plan.topology),
            "jobs": [
                {
                    "name": job.name,
                    "plan": plan_document(job.plan),
                    "deadline": 2,
                    "preserve_rounds": True,
                }
            ],
        }
        self.assertEqual(
            read_workload_jobs(manifest), (replace(job, preserve_rounds=True),)
        )
        manifest["jobs"][0]["request"] = {"collective": "allgather", "chunks": 1}
        with self.assertRaisesRegex(ValueError, "exactly one request or plan"):
            read_workload_jobs(manifest)
        with self.assertRaisesRegex(ValueError, "manifest exceeds its work budget"):
            read_workload_jobs(manifest, max_work_items=1)

    def test_mixed_workload_keeps_each_jobs_original_inputs(self):
        jobs = _mixed_jobs()
        schedule = place_workload(jobs, ((0, 0, 1, 1), (1, 1)))
        stats = validate_workload(schedule)
        self.assertEqual(stats.schedule.rounds, 2)
        self.assertEqual(
            [(job.name, job.start, job.finish) for job in stats.jobs],
            [("gradients", 0, 2), ("parameters", 1, 2)],
        )
        self.assertEqual(stats.peak_reductions_per_rank, (1, 1))
        plan = schedule.plan
        self.assertEqual(plan.request.input_counts, (3, 3))
        self.assertEqual(
            plan.request.output_sources,
            (
                ((Slot(0, 0), Slot(1, 0)), (Slot(0, 2),), (Slot(1, 2),)),
                ((Slot(0, 1), Slot(1, 1)), (Slot(0, 2),), (Slot(1, 2),)),
            ),
        )
        original = ((2, 3, 10), (5, 7, 20))
        self.assertEqual(
            replay_plan(plan, original).values, ((7, 10, 20), (10, 10, 20))
        )
        xml = read_commscheduler_xml(export_commscheduler_xml(plan))
        result = replay_runtime_message(
            xml, CatalogQuery("custom", 2, 3, 4, request=plan.request), original
        )
        self.assertEqual(result.values, ((7, 10, 20), (10, 10, 20)))
        self.assertEqual(result.origins, plan.request.output_sources)
        self.assertEqual(
            read_workload_schedule(workload_schedule_document(schedule)), schedule
        )

    def test_capacity_contract_and_timing_tampering_are_rejected(self):
        jobs = _mixed_jobs()
        with self.assertRaisesRegex(ValueError, "before its release"):
            place_workload(jobs, ((0, 0, 1, 1), (0, 0)))
        with self.assertRaisesRegex(ValueError, "misses its deadline"):
            place_workload(jobs, ((0, 0, 2, 2), (1, 1)))
        with self.assertRaisesRegex(ValueError, "capacity of link"):
            place_workload(
                (jobs[0], replace(jobs[1], release=0)), ((0, 0, 1, 1), (0, 0))
            )
        with self.assertRaisesRegex(ValueError, "reads unavailable"):
            place_workload(jobs, ((0, 0, 0, 1), (1, 1)))
        schedule = place_workload(jobs, ((0, 0, 1, 1), (1, 1)))
        extra = replace(schedule.plan, rounds=(*schedule.plan.rounds, ()))
        with self.assertRaisesRegex(
            ValueError, "differs from its verified job placements"
        ):
            validate_workload(replace(schedule, plan=extra))

    def test_preserved_barriers_and_local_reduction_slots(self):
        topology = Topology.preset("complete", 2)
        lane = compile_plan(topology, Request("allgather", 2))
        job = WorkloadJob("phases", lane, preserve_rounds=True)
        with self.assertRaisesRegex(ValueError, "source round barrier"):
            place_workload((job,), ((1, 1, 0, 0),))
        place_workload((replace(job, preserve_rounds=False),), ((1, 1, 0, 0),))

        topology = Topology.preset("complete", 2, capacity=2)
        summed = compile_plan(topology, Request("reduce-scatter", 1))
        weights = (WorkloadJob("left", summed), WorkloadJob("right", summed))
        with self.assertRaisesRegex(ValueError, "reduction limit at rank"):
            place_workload(
                weights, ((0, 0, 1, 1), (0, 0, 1, 1)), max_reductions_per_rank=1
            )
        valid = place_workload(
            weights, ((0, 0, 1, 1), (0, 0, 2, 2)), max_reductions_per_rank=1
        )
        self.assertEqual(validate_workload(valid).peak_reductions_per_rank, (1, 1))

    def test_idle_jobs_finish_at_release_without_a_sender(self):
        topology = Topology(1, ())
        plan = compile_plan(topology, Request("allreduce", 1))
        job = WorkloadJob("local", plan, release=3, deadline=3)
        schedule = place_workload((job,), ((),))
        self.assertEqual(len(schedule.plan.rounds), 3)
        self.assertEqual(replay_plan(schedule.plan, ((51,),)).values, ((51,),))
        self.assertEqual(validate_workload(schedule).jobs[0].finish, 3)
        enormous = replace(job, release=10**9, deadline=None)
        with self.assertRaisesRegex(ValueError, "exceeds its work budget"):
            place_workload((enormous,), ((),))
        with self.assertRaisesRegex(ValueError, "duplicate workload job"):
            place_workload((job, job), ((), ()))


@unittest.skipUnless(find_spec("z3"), "exact workload planning requires z3-solver")
class ExactWorkloadTests(unittest.TestCase):
    def test_cli_routes_requests_and_rechecks_the_saved_witness(self):
        def run(*args, check=True):
            return subprocess.run(
                [sys.executable, "-m", "commscheduler", *args],
                check=check,
                text=True,
                capture_output=True,
            )

        source = str(EXAMPLES / "workload-gradient-exchange.json")
        with TemporaryDirectory() as folder:
            witness = Path(folder) / "jobs.json"
            run("plan-workload", source, "--max-rounds", "2", "-o", str(witness))
            report = json.loads(
                run(
                    "check-workload", str(witness), "--reprove-timeout-ms", "1000"
                ).stdout
            )
            self.assertEqual(
                (report["minimum_rounds"], report["schedule"]["rounds"]), (2, 2)
            )
            document = json.loads(
                run("check-workload", str(witness), "--format", "schedule").stdout
            )
            self.assertEqual(
                replay_plan(read_plan(document), ((2, 3, 10), (5, 7, 20))).values,
                ((7, 10, 20), (10, 10, 20)),
            )
            original = witness.read_bytes()
            failed = run(
                "plan-workload",
                source,
                "--max-rounds",
                "1",
                "-o",
                str(witness),
                check=False,
            )
            self.assertIn("workload deadline", failed.stderr)
            self.assertEqual(witness.read_bytes(), original)

            slow = place_workload(_broadcast_jobs(shared=False), ((0, 1), (2, 3)))
            witness.write_text(json.dumps(workload_schedule_document(slow)))
            report = json.loads(
                run(
                    "check-workload", str(witness), "--reprove-timeout-ms", "1000"
                ).stdout
            )
            self.assertEqual(
                (report["minimum_rounds"], report["schedule"]["rounds"]), (2, 4)
            )
            failed = run(
                "check-workload",
                str(witness),
                "--format",
                "schedule",
                "--reprove-timeout-ms",
                "1000",
                check=False,
            )
            self.assertIn("proven minimum of 2", failed.stderr)

    def test_overlap_uses_idle_links_during_another_jobs_reduction(self):
        jobs = _mixed_jobs()
        self.assertFalse(enumerate_workload(jobs, 1))
        self.assertTrue(enumerate_workload(jobs, 2))
        schedule = compile_workload(jobs, max_rounds=3)
        stats = validate_workload(schedule)
        self.assertEqual(len(schedule.plan.rounds), 2)
        self.assertEqual(
            [(job.start, job.finish) for job in stats.jobs], [(0, 2), (1, 2)]
        )
        with self.assertRaises(WorkloadPlanningError) as short:
            compile_workload(jobs, max_rounds=1)
        self.assertEqual(short.exception.reason, "infeasible")

    def test_shared_port_requires_an_additional_round_and_respects_deadlines(self):
        jobs = _broadcast_jobs()
        self.assertFalse(enumerate_workload(jobs, 2))
        self.assertTrue(enumerate_workload(jobs, 3))
        solution = compile_workload(jobs, max_rounds=4)
        self.assertEqual(len(solution.plan.rounds), 3)
        self.assertEqual(
            replay_plan(solution.plan, ((7,), (), (11,))).values, ((7, 11),) * 3
        )
        self.assertEqual(
            len(
                compile_workload(
                    _broadcast_jobs(shared=False), max_rounds=4
                ).plan.rounds
            ),
            2,
        )
        windowed = (
            replace(jobs[0], deadline=2),
            replace(jobs[1], release=1, deadline=3),
        )
        stats = validate_workload(compile_workload(windowed, max_rounds=3))
        self.assertEqual(
            [(job.start, job.finish) for job in stats.jobs], [(0, 2), (1, 3)]
        )
        conflicting = tuple(replace(job, deadline=2) for job in jobs)
        with self.assertRaises(WorkloadPlanningError) as impossible:
            compile_workload(conflicting, max_rounds=4)
        self.assertEqual(impossible.exception.reason, "infeasible")

    def test_rank_reduction_cap_is_a_shared_resource(self):
        topology = Topology.preset("complete", 2, capacity=2)
        plan = compile_plan(topology, Request("reduce-scatter", 1))
        jobs = tuple(WorkloadJob(name, plan) for name in ("first", "second"))
        self.assertTrue(enumerate_workload(jobs, 2))
        self.assertFalse(enumerate_workload(jobs, 2, reduction_limit=1))
        self.assertTrue(enumerate_workload(jobs, 3, reduction_limit=1))
        stats = validate_workload(
            compile_workload(jobs, max_rounds=4, max_reductions_per_rank=1)
        )
        self.assertEqual(
            (stats.schedule.rounds, stats.peak_reductions_per_rank), (3, (1, 1))
        )

    def test_timeout_and_work_limits_do_not_report_infeasibility(self):
        jobs = _broadcast_jobs()
        with (
            patch("commscheduler.authoring_exact._MAX_MODEL_TERMS", 1),
            self.assertRaises(WorkloadPlanningError) as model,
        ):
            compile_workload(jobs, max_rounds=4)
        self.assertEqual(model.exception.reason, "model-limit")
        with self.assertRaises(WorkloadPlanningError) as work:
            compile_workload(jobs, max_rounds=4, max_work_items=1)
        self.assertEqual(work.exception.reason, "work-limit")
        with (
            patch(
                "commscheduler.authoring_exact._Encoding.witness",
                side_effect=_ExactUnproved("timeout", "test timeout"),
            ),
            self.assertRaises(WorkloadPlanningError) as stopped,
        ):
            compile_workload(jobs, max_rounds=4)
        self.assertEqual(stopped.exception.reason, "timeout")


if __name__ == "__main__":
    unittest.main()
