# Licensed under the MIT License.

"""Plan a mixed-host exchange from saved GPU labels and replay its XML."""

import json
from pathlib import Path

from commscheduler import (
    compile_distributed_alltoall,
    export_commscheduler_xml,
    load_fabric_layout,
    read_commscheduler_xml,
    verify_runtime_replay,
)


def main():
    layout = Path(__file__).resolve().parent / "fabric-two-hosts/layout.json"
    fabric = load_fabric_layout(layout)
    plan = compile_distributed_alltoall(fabric.topology, fabric.groups).plan
    ranks = fabric.topology.ranks
    inputs = tuple(
        tuple(100 * rank + peer for peer in range(ranks)) for rank in range(ranks)
    )
    runtime = read_commscheduler_xml(export_commscheduler_xml(plan, channels=2))
    replay = verify_runtime_replay(plan, runtime, inputs, dtype="int32")
    print(
        json.dumps(
            {
                "locations": [[item.host, item.device] for item in fabric.locations],
                "rounds": replay.reference.stats.rounds,
                "group_peaks": dict(replay.reference.stats.capacity_group_peaks),
                "values": replay.runtime.values,
                "checked_output_origins": sum(map(len, replay.runtime.origins)),
            }
        )
    )


if __name__ == "__main__":
    main()
