# Licensed under the MIT License.

"""Use local sums and two cross-host transfers in a fused AllReduce."""

import json
from pathlib import Path

from commscheduler import (
    Request,
    compile_fused_reduction,
    export_fused_reduction_xml,
    read_hierarchy,
    read_commscheduler_xml,
    replay_runtime_program,
    validate_fused_reduction,
)
from commscheduler.io import read_topology


def main():
    folder = Path(__file__).resolve().parent
    topology = read_topology(
        json.loads((folder / "hierarchy-shared-rails-topology.json").read_text())
    )
    hosts = read_hierarchy(
        json.loads((folder / "hierarchy-two-groups.json").read_text())
    )
    trace = compile_fused_reduction(
        topology,
        Request("allreduce", 1),
        hosts=hosts,
        max_steps=3,
        max_fabric_transfers=2,
    )
    stats = validate_fused_reduction(trace)
    runtime = read_commscheduler_xml(export_fused_reduction_xml(trace))
    result = replay_runtime_program(runtime, ((5,), (3,), (10,), (11,)))
    print(
        json.dumps(
            {
                "steps": len(trace.steps),
                "fabric_transfers": stats.fabric_transfers,
                "outputs": result.values,
            }
        )
    )


if __name__ == "__main__":
    main()
