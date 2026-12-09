# Licensed under the MIT License.

"""Export a hierarchical AllReduce that fits an eight-slot scratch budget."""

import json

from commscheduler import (
    RankGroup,
    Request,
    Topology,
    compile_hierarchical_plan,
    export_commscheduler_xml,
    read_commscheduler_xml,
    verify_runtime_replay,
)


def main():
    topology = Topology.preset("line", 4, capacity=2)
    hosts = (RankGroup(0, (0, 1)), RankGroup(2, (2, 3)))
    plan = compile_hierarchical_plan(topology, Request("allreduce", 4), hosts)
    greedy = read_commscheduler_xml(export_commscheduler_xml(plan, channels=2, reuse_scratch=True))
    bounded = read_commscheduler_xml(
        export_commscheduler_xml(plan, channels=2, exact_scratch=True, max_scratch_slots=8)
    )
    inputs = ((1, 2, 3, 4), (4, 3, 2, 1), (8, 7, 6, 5), (3, 5, 7, 9))
    checked = verify_runtime_replay(plan, bounded, inputs, dtype="int32")
    print(
        json.dumps(
            {
                "greedy_scratch_slots": greedy.stats.scratch_chunks,
                "bounded_scratch_slots": bounded.stats.scratch_chunks,
                "values": checked.runtime.values,
                "contributors_per_scalar": len(checked.runtime.origins[0][0]),
            }
        )
    )


if __name__ == "__main__":
    main()
