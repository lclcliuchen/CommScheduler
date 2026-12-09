# Licensed under the MIT License.

"""Choose routes across two hosts and check the resulting AllToAll."""

import json
from pathlib import Path

from commscheduler import (
    compile_distributed_alltoall,
    export_commscheduler_xml,
    read_hierarchy,
    read_commscheduler_xml,
    replay_runtime_program,
    validate_distributed_alltoall,
)
from commscheduler.io import read_topology


def main():
    folder = Path(__file__).resolve().parent
    topology = read_topology(
        json.loads((folder / "distributed-two-rail-topology.json").read_text())
    )
    hosts = read_hierarchy(
        json.loads((folder / "hierarchy-two-groups.json").read_text())
    )
    exchange = compile_distributed_alltoall(topology, hosts, mode="exact", max_rounds=6)
    validate_distributed_alltoall(exchange)
    runtime = read_commscheduler_xml(export_commscheduler_xml(exchange.plan))
    inputs = tuple(
        tuple(100 * source + target for target in range(topology.ranks))
        for source in range(topology.ranks)
    )
    result = replay_runtime_program(runtime, inputs)
    print(json.dumps({"rounds": len(exchange.plan.rounds), "outputs": result.values}))


if __name__ == "__main__":
    main()
