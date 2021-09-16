import unittest
from dataclasses import replace

from msccl import (
    CatalogQuery,
    Request,
    Slot,
    Topology,
    WorkloadJob,
    compile_plan,
    export_msccl_xml,
    place_workload,
    read_msccl_xml,
    read_workload_schedule,
    simulate,
    simulate_runtime_message,
    validate_workload,
    workload_schedule_document,
)


def _mixed_jobs():
    topology = Topology.preset("complete", 2)
    scatter = compile_plan(topology, Request("reduce-scatter", 1))
    gather = compile_plan(topology, Request("allgather", 1))
    return WorkloadJob("gradients", scatter, deadline=2), WorkloadJob(
        "parameters", gather, release=1, deadline=2
    )


class PlacedWorkloadTests(unittest.TestCase):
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
        self.assertEqual(simulate(plan, original), ((7, 10, 20), (10, 10, 20)))
        xml = read_msccl_xml(export_msccl_xml(plan))
        result = simulate_runtime_message(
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
        self.assertEqual(simulate(schedule.plan, ((51,),)), ((51,),))
        self.assertEqual(validate_workload(schedule).jobs[0].finish, 3)
        enormous = replace(job, release=10**9, deadline=None)
        with self.assertRaisesRegex(ValueError, "exceeds its work budget"):
            place_workload((enormous,), ((),))
        with self.assertRaisesRegex(ValueError, "duplicate workload job"):
            place_workload((job, job), ((), ()))


if __name__ == "__main__":
    unittest.main()
