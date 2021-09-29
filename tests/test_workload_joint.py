import unittest
from collections import Counter
from dataclasses import replace
from importlib.util import find_spec
from itertools import combinations
from unittest.mock import patch

from msccl import (
    CapacityGroup,
    Link,
    Request,
    Topology,
    WorkloadJob,
    WorkloadPlanningError,
    WorkloadRequest,
    compile_joint_workload,
    compile_plan,
    compile_workload,
    read_workload_schedule,
    simulate,
    validate_workload,
    workload_schedule_document,
)
from msccl.exact import _ExactUnproved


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


def enumerate_broadcasts(topology, jobs, horizon):
    """Explore every availability state for tiny single-chunk broadcasts."""
    states = {tuple(frozenset((job.request.root,)) for job in jobs)}
    links = {(edge.source, edge.target): edge.capacity for edge in topology.links}
    for step in range(horizon):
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
                    traffic = Counter((source, target) for _, source, target in moves)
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
            simulate(witness.plan, ((17, 23), (), (), ())), ((17, 23),) * 4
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
            simulate(witness.plan, ((1, 2, 4, 8), (16, 32, 64, 128))),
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
                "msccl.workload_joint.exact._Encoding.witness",
                side_effect=_ExactUnproved("timeout", "expired"),
            ),
            self.assertRaises(WorkloadPlanningError) as failure,
        ):
            compile_joint_workload(topology, jobs, max_rounds=3)
        self.assertEqual(failure.exception.reason, "timeout")
