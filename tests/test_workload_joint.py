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
    CustomRequest,
    Link,
    Request,
    Slot,
    Topology,
    WorkloadJob,
    WorkloadPlanningError,
    WorkloadRequest,
    WorkloadReservation,
    compile_joint_workload,
    compile_plan,
    compile_workload,
    read_joint_workload,
    read_workload_jobs,
    read_workload_schedule,
    replay_plan,
    validate_workload,
    workload_schedule_document,
)
from commscheduler.exact import _ExactUnproved
from commscheduler.io import plan_document

EXAMPLE = (
    Path(__file__).resolve().parents[1] / "examples/workload-alternate-relays.json"
)
RESERVED_EXAMPLE = EXAMPLE.with_name("workload-reserved-egress.json")


def diamond(*, limited_tail=False):
    groups = (
        CapacityGroup("north", 2, ((0, 1), (2, 3))),
        CapacityGroup("south", 2, ((0, 2), (1, 3))),
    )
    if limited_tail:
        groups += (CapacityGroup("tail", 1, ((1, 3), (2, 3))),)
    topology = Topology(
        4,
        (Link(0, 1, 2), Link(0, 2, 2), Link(1, 3), Link(2, 3, cost=2)),
        groups,
    )
    jobs = tuple(
        WorkloadRequest(name, Request("broadcast", 1, 0)) for name in ("left", "right")
    )
    return topology, jobs


def enumerate_broadcasts(topology, jobs, horizon, *, occupied=()):
    """Explore every availability state for tiny single-chunk broadcasts."""
    states = {tuple(frozenset((job.request.root,)) for job in jobs)}
    links = {(edge.source, edge.target): edge.capacity for edge in topology.links}
    for step in range(horizon):
        reserved = Counter(
            (src, dst) for earlier, src, dst in occupied if earlier == step
        )
        next_states = set()
        for state in states:
            eligible = [
                (index, source, target)
                for index, job in enumerate(jobs)
                if job.release <= step and (job.deadline is None or step < job.deadline)
                for source, target in links
                if source in state[index] and target not in state[index]
            ]
            for size in range(len(eligible) + 1):
                for moves in combinations(eligible, size):
                    traffic = reserved + Counter(
                        (source, target) for _, source, target in moves
                    )
                    if any(
                        count > links[edge] for edge, count in traffic.items()
                    ) or any(
                        sum(traffic[edge] for edge in group.links) > group.capacity
                        for group in topology.capacity_groups
                    ):
                        continue
                    updated = [set(row) for row in state]
                    for job_index, _, target in moves:
                        updated[job_index].add(target)
                    next_states.add(tuple(map(frozenset, updated)))
        states = next_states
    return any(
        all(len(covered) == topology.ranks for covered in state) for state in states
    )


@unittest.skipUnless(find_spec("z3"), "joint workload planning requires z3-solver")
class JointWorkloadTests(unittest.TestCase):
    def test_reserved_transfer_keeps_position_and_routes_around_occupied_links(self):
        for limited_tail, minimum in ((False, 2), (True, 3)):
            with self.subTest(limited_tail=limited_tail):
                topology, flexible = diamond(limited_tail=limited_tail)
                request = CustomRequest((0, 1, 0, 0), ((), (), (), ((Slot(1, 0),),)))
                fixed = WorkloadJob(
                    "reserved",
                    compile_plan(topology, request),
                    release=1,
                    preserve_rounds=True,
                )
                reservation = WorkloadReservation(fixed, (1,))
                jobs = (reservation, flexible[0])
                self.assertFalse(
                    enumerate_broadcasts(
                        topology, flexible[:1], minimum - 1, occupied=((1, 1, 3),)
                    )
                )
                self.assertTrue(
                    enumerate_broadcasts(
                        topology, flexible[:1], minimum, occupied=((1, 1, 3),)
                    )
                )
                with self.assertRaises(WorkloadPlanningError) as failure:
                    compile_joint_workload(topology, jobs, max_rounds=minimum - 1)
                self.assertEqual(failure.exception.reason, "infeasible")
                witness = compile_joint_workload(topology, jobs, max_rounds=minimum)
                self.assertEqual(witness.reserved_jobs, ("reserved",))
                self.assertEqual(
                    (witness.jobs[0], witness.placements[0]), (fixed, (1,))
                )
                self.assertEqual(len(witness.plan.rounds), minimum)
                self.assertEqual(
                    replay_plan(witness.plan, ((41,), (73,), (), ())).values,
                    ((41,), (41,), (41,), (73, 41)),
                )
                self.assertEqual(
                    read_workload_schedule(workload_schedule_document(witness)), witness
                )

    def test_reservations_can_use_the_whole_local_reduction_capacity(self):
        topology = Topology.preset("complete", 2, capacity=2)
        request = Request("reduce-scatter", 1)
        fixed = WorkloadJob("reserved", compile_plan(topology, request))
        reservation = WorkloadReservation(fixed, (0, 0, 1, 1))
        jobs = (WorkloadRequest("dynamic", request), reservation)
        with self.assertRaisesRegex(
            WorkloadPlanningError, "no joint workload schedule"
        ):
            compile_joint_workload(
                topology, jobs, max_rounds=2, max_reductions_per_rank=1
            )
        result = compile_joint_workload(
            topology, jobs, max_rounds=3, max_reductions_per_rank=1
        )
        self.assertEqual((result.jobs[1], result.placements[1]), (fixed, (0, 0, 1, 1)))
        self.assertEqual(len(result.plan.rounds), 3)
        self.assertEqual(validate_workload(result).peak_reductions_per_rank, (1, 1))
        self.assertEqual(
            replay_plan(result.plan, ((1, 3, 5, 7), (11, 13, 17, 19))).values,
            ((12, 22), (16, 26)),
        )

    def test_fully_reserved_workload_and_invalid_reservations(self):
        topology = Topology.preset("complete", 2)
        plan = compile_plan(topology, Request("broadcast", 1, 0))
        job = WorkloadJob("original", plan, release=2)
        reservation = WorkloadReservation(job, (3,))
        witness = compile_joint_workload(topology, (reservation,), max_rounds=4)
        self.assertEqual((witness.placements, len(witness.plan.rounds)), (((3,),), 4))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "reserved.json"
            path.write_text(json.dumps(workload_schedule_document(witness)))
            check = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "commscheduler",
                    "check-workload",
                    str(path),
                    "--reprove-timeout-ms",
                    "2000",
                ],
                check=True,
                text=True,
                capture_output=True,
            )
            report = json.loads(check.stdout)
            self.assertEqual(
                (report["minimum_rounds"], report["reserved_jobs"]), (4, ["original"])
            )
        with self.assertRaisesRegex(WorkloadPlanningError, "requires 4 rounds"):
            compile_joint_workload(topology, (reservation,), max_rounds=3)
        with self.assertRaisesRegex(ValueError, "before its release"):
            compile_joint_workload(
                topology, (replace(reservation, placements=(1,)),), max_rounds=4
            )
        conflict = replace(reservation, job=replace(job, name="conflict"))
        with self.assertRaisesRegex(ValueError, "exceeds capacity of link"):
            compile_joint_workload(topology, (reservation, conflict), max_rounds=4)
        with self.assertRaisesRegex(ValueError, "different topology"):
            compile_joint_workload(
                Topology.preset("complete", 2, capacity=2), (reservation,), max_rounds=4
            )
        with self.assertRaisesRegex(ValueError, "unknown job"):
            replace(witness, reserved_jobs=("missing",))
        with self.assertRaisesRegex(ValueError, "more than once"):
            replace(witness, reserved_jobs=("original", "original"))
        with self.assertRaisesRegex(ValueError, "only joint"):
            replace(witness, routing="fixed")

    def test_cli_reproves_routes_and_checks_the_witness_format(self):
        def run(*args, check=True):
            return subprocess.run(
                [sys.executable, "-m", "commscheduler", *args],
                check=check,
                text=True,
                capture_output=True,
            )

        with TemporaryDirectory() as folder:
            witness = Path(folder) / "routed.json"
            run(
                "plan-workload",
                str(EXAMPLE),
                "--routing",
                "joint",
                "--max-rounds",
                "2",
                "-o",
                str(witness),
            )
            report = json.loads(
                run(
                    "check-workload", str(witness), "--reprove-timeout-ms", "2000"
                ).stdout
            )
            self.assertEqual(
                (
                    report["routing"],
                    report["minimum_rounds"],
                    report["schedule"]["rounds"],
                ),
                ("joint", 2, 2),
            )
            run("plan-workload", str(EXAMPLE), "--max-rounds", "3", "-o", str(witness))
            slow = json.loads(witness.read_text())
            self.assertNotIn("routing", slow)
            slow["routing"] = "joint"
            witness.write_text(json.dumps(slow))
            report = json.loads(
                run(
                    "check-workload", str(witness), "--reprove-timeout-ms", "2000"
                ).stdout
            )
            self.assertEqual(
                (report["minimum_rounds"], report["schedule"]["rounds"]), (2, 3)
            )
            result = run(
                "check-workload",
                str(witness),
                "--reprove-timeout-ms",
                "2000",
                "--format",
                "schedule",
                check=False,
            )
            self.assertIn("proven minimum of 2", result.stderr)

    def test_joint_manifest_rejects_fixed_routes_and_barriers(self):
        document = json.loads(EXAMPLE.read_text())
        topology, jobs = read_joint_workload(document)
        self.assertEqual((topology, jobs), diamond())
        with self.assertRaisesRegex(ValueError, "exceeds its work budget"):
            read_joint_workload(document, max_work_items=1)
        job = document["jobs"][0]
        job["preserve_rounds"] = True
        with self.assertRaisesRegex(ValueError, "source round barriers"):
            read_joint_workload(document)
        del job["preserve_rounds"], job["request"]
        job["plan"] = plan_document(compile_plan(topology, jobs[0].request))
        with self.assertRaisesRegex(ValueError, "reserved Plans to supply placements"):
            read_joint_workload(document)

    def test_joint_manifest_keeps_reservations_in_cli_witness_and_reproof(self):
        document = json.loads(RESERVED_EXAMPLE.read_text())
        topology, (reservation, flexible) = read_joint_workload(document)
        self.assertEqual(reservation.placements, (1,))
        self.assertEqual(reservation.job.plan.topology, topology)
        self.assertEqual(flexible.deadline, 2)
        with self.assertRaisesRegex(ValueError, "placements require joint routing"):
            read_workload_jobs(document)
        with TemporaryDirectory() as folder:
            witness = Path(folder) / "reserved.json"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "commscheduler",
                    "plan-workload",
                    str(RESERVED_EXAMPLE),
                    "--routing",
                    "joint",
                    "--max-rounds",
                    "2",
                    "-o",
                    str(witness),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            saved = read_workload_schedule(json.loads(witness.read_text()))
            self.assertEqual(
                (saved.jobs[0], saved.placements[0]),
                (reservation.job, reservation.placements),
            )
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "commscheduler",
                    "check-workload",
                    str(witness),
                    "--reprove-timeout-ms",
                    "2000",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            result = json.loads(completed.stdout)
            self.assertEqual(
                (result["minimum_rounds"], result["reserved_jobs"]), (2, ["checkpoint"])
            )

    def test_broadcasts_select_different_relays_to_use_both_paths(self):
        topology, jobs = diamond()
        fixed = tuple(
            WorkloadJob(job.name, compile_plan(topology, job.request)) for job in jobs
        )
        self.assertEqual(len(compile_workload(fixed, max_rounds=4).plan.rounds), 3)
        self.assertFalse(enumerate_broadcasts(topology, jobs, 1))
        self.assertTrue(enumerate_broadcasts(topology, jobs, 2))
        witness = compile_joint_workload(topology, jobs, max_rounds=4)
        self.assertEqual(validate_workload(witness).schedule.rounds, 2)
        self.assertEqual(
            replay_plan(witness.plan, ((17, 23), (), (), ())).values, ((17, 23),) * 4
        )
        self.assertEqual(
            {op.source.rank for op in witness.plan.rounds[-1] if op.target.rank == 3},
            {1, 2},
        )
        self.assertEqual(witness.routing, "joint")
        self.assertEqual(
            read_workload_schedule(workload_schedule_document(witness)), witness
        )

    def test_capacity_group_and_time_windows_match_independent_copy_oracle(self):
        topology, jobs = diamond(limited_tail=True)
        self.assertFalse(enumerate_broadcasts(topology, jobs, 2))
        self.assertTrue(enumerate_broadcasts(topology, jobs, 3))
        witness = compile_joint_workload(topology, jobs, max_rounds=4)
        self.assertEqual(len(witness.plan.rounds), 3)
        jobs = (replace(jobs[0], deadline=2), replace(jobs[1], release=1, deadline=3))
        self.assertFalse(enumerate_broadcasts(topology, jobs, 2))
        self.assertTrue(enumerate_broadcasts(topology, jobs, 3))
        stats = validate_workload(compile_joint_workload(topology, jobs, max_rounds=4))
        self.assertEqual(
            [(job.start, job.finish) for job in stats.jobs], [(0, 2), (1, 3)]
        )
        with self.assertRaisesRegex(
            WorkloadPlanningError, "cannot meet its deadline"
        ) as failure:
            compile_joint_workload(
                topology, (replace(jobs[1], deadline=2),), max_rounds=4
            )
        self.assertEqual(failure.exception.reason, "infeasible")

    def test_reductions_respect_local_capacity_and_exact_original_values(self):
        topology = Topology.preset("complete", 2, capacity=2)
        jobs = tuple(
            WorkloadRequest(name, Request("reduce-scatter", 1))
            for name in ("gradient-a", "gradient-b")
        )
        with self.assertRaises(WorkloadPlanningError) as failure:
            compile_joint_workload(
                topology, jobs, max_rounds=2, max_reductions_per_rank=1
            )
        self.assertEqual(failure.exception.reason, "infeasible")
        witness = compile_joint_workload(
            topology, jobs, max_rounds=3, max_reductions_per_rank=1
        )
        self.assertEqual(len(witness.plan.rounds), 3)
        self.assertEqual(validate_workload(witness).peak_reductions_per_rank, (1, 1))
        self.assertEqual(
            replay_plan(witness.plan, ((1, 2, 4, 8), (16, 32, 64, 128))).values,
            ((17, 68), (34, 136)),
        )
        parallel = compile_joint_workload(topology, jobs, max_rounds=2)
        self.assertEqual(validate_workload(parallel).peak_reductions_per_rank, (2, 2))

    def test_local_release_and_bounded_search_termination(self):
        topology = Topology(1, ())
        job = WorkloadRequest("host", Request("allreduce", 1), release=4, deadline=4)
        trace = compile_joint_workload(topology, (job,), max_rounds=4)
        self.assertEqual(len(trace.plan.rounds), 4)
        self.assertEqual(validate_workload(trace).jobs[0].finish, 4)
        with self.assertRaisesRegex(WorkloadPlanningError, "need at least 4 rounds"):
            compile_joint_workload(topology, (job,), max_rounds=3)
        with self.assertRaisesRegex(WorkloadPlanningError, "cannot reach"):
            compile_joint_workload(Topology(2, ()), (job,), max_rounds=10)
        with self.assertRaisesRegex(WorkloadPlanningError, "work budget"):
            compile_joint_workload(topology, (job,), max_rounds=4, max_work_items=1)
        topology, jobs = diamond()
        with (
            patch(
                "commscheduler.workload_joint.exact._Encoding.witness",
                side_effect=_ExactUnproved("timeout", "expired"),
            ),
            self.assertRaises(WorkloadPlanningError) as failure,
        ):
            compile_joint_workload(topology, jobs, max_rounds=3)
        self.assertEqual(failure.exception.reason, "timeout")
