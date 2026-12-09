# Licensed under the MIT License.

"""Compile an AllReduce with leaders chosen within each memory NUMA node."""

import json
from pathlib import Path

from commscheduler import (
    Request,
    Transfer,
    compile_hierarchical_plan,
    export_commscheduler_xml,
    numa_rank_groups,
    parse_nvidia_smi_topology,
    read_commscheduler_xml,
    verify_runtime_replay,
)


def main():
    path = Path(__file__).with_name("numa-dual-socket.txt")
    captured = parse_nvidia_smi_topology(path.read_text(encoding="utf-8"))
    selected = captured.select_devices(("GPU7", "GPU8", "GPU0", "GPU5", "GPU2"))
    groups = numa_rank_groups(selected)
    plan = compile_hierarchical_plan(selected.topology, Request("allreduce", 2), groups)
    memberships = {member: group.leader for group in groups for member in group.members}
    handoffs = sorted(
        (op.source.rank, op.target.rank)
        for row in plan.rounds
        for op in row
        if isinstance(op, Transfer)
        and memberships[op.source.rank] != memberships[op.target.rank]
    )

    ranks = selected.topology.ranks
    source = tuple(
        tuple(100 * rank + offset for offset in range(4)) for rank in range(ranks)
    )
    runtime = read_commscheduler_xml(
        export_commscheduler_xml(plan, channels=2, inplace=True, reuse_scratch=True)
    )
    checked = verify_runtime_replay(
        plan, runtime, source, dtype="int32", elements_per_chunk=2
    )
    print(
        json.dumps(
            {
                "rank_order": selected.gpu_labels,
                "leader_devices": [
                    selected.gpu_labels[group.leader] for group in groups
                ],
                "cross_numa_links": handoffs,
                "rank_zero_result": checked.runtime.values[0],
                "checked_values": sum(map(len, checked.runtime.values)),
                "checked_contributors": sum(
                    len(origins) for row in checked.runtime.origins for origins in row
                ),
            }
        )
    )


if __name__ == "__main__":
    main()
