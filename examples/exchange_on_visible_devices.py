# Licensed under the MIT License.

"""Plan an exchange on the four GPUs visible to a two-host communicator."""

import json
from pathlib import Path

from commscheduler import (
    compile_distributed_alltoall,
    export_commscheduler_xml,
    read_fabric_layout,
    read_commscheduler_xml,
    verify_runtime_replay,
)


def main():
    folder = Path(__file__).resolve().parent / "fabric-two-hosts"
    layout = json.loads((folder / "layout.json").read_text(encoding="utf-8"))
    layout["hosts"][1]["capture"]["devices"] = ["GPU1", "GPU7"]
    fabric = read_fabric_layout(layout, capture_directory=folder)
    plan = compile_distributed_alltoall(fabric.topology, fabric.groups).plan

    ranks = fabric.topology.ranks
    inputs = tuple(
        tuple(100 * sender + peer for peer in range(ranks)) for sender in range(ranks)
    )
    runtime = read_commscheduler_xml(export_commscheduler_xml(plan, channels=2))
    checked = verify_runtime_replay(plan, runtime, inputs, dtype="int32")
    print(
        json.dumps(
            {
                "locations": [[item.host, item.device] for item in fabric.locations],
                "rounds": checked.reference.stats.rounds,
                "group_peaks": dict(checked.reference.stats.capacity_group_peaks),
                "values": checked.runtime.values,
                "source_offsets": [
                    [[(slot.rank, slot.index) for slot in origins] for origins in row]
                    for row in checked.runtime.origins
                ],
            }
        )
    )


if __name__ == "__main__":
    main()
