# Licensed under the MIT License.

"""Route a captured two-host exchange through a GPU approved for peer access."""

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
    layout["hosts"][1]["capture"]["peer_access"] = [{"path": "right-peer-access.txt"}]
    fabric = read_fabric_layout(layout, capture_directory=folder)
    witness = compile_distributed_alltoall(fabric.topology, fabric.groups)

    devices = {
        location.device: rank
        for rank, location in enumerate(fabric.locations)
        if location.host == "right-host"
    }
    relay = next(
        item
        for item in witness.routes
        if (item.source, item.target) == (devices["GPU7"], devices["GPU1"])
    )
    ranks = fabric.topology.ranks
    data = tuple(
        tuple(100 * source + target for target in range(ranks))
        for source in range(ranks)
    )
    program = read_commscheduler_xml(
        export_commscheduler_xml(witness.plan, channels=2, reuse_scratch=True)
    )
    checked = verify_runtime_replay(witness.plan, program, data, dtype="int32")
    print(
        json.dumps(
            {
                "right_host_path": [
                    fabric.locations[rank].device for rank in relay.path
                ],
                "rounds": checked.reference.stats.rounds,
                "shared_fabric_peak": dict(
                    checked.reference.stats.capacity_group_peaks
                )["shared-fabric"],
                "rank_zero_output": checked.runtime.values[0],
                "checked_values": sum(map(len, checked.runtime.values)),
                "checked_origins": sum(map(len, checked.runtime.origins)),
            }
        )
    )


if __name__ == "__main__":
    main()
