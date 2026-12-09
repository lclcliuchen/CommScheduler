# Licensed under the MIT License.

"""Reuse a two-channel in-place XML program after hosts change rank order."""

import json
from pathlib import Path

from commscheduler import (
    CatalogQuery,
    Request,
    Slot,
    compile_plan,
    export_commscheduler_xml,
    migrate_fabric_xml,
    read_fabric_layout,
    read_commscheduler_xml,
    replay_runtime_message,
)


def main():
    captures = Path(__file__).resolve().parent / "fabric-two-hosts"
    layout = json.loads((captures / "layout.json").read_text(encoding="utf-8"))
    source = read_fabric_layout(layout, capture_directory=captures)
    target = read_fabric_layout(
        dict(layout, hosts=layout["hosts"][::-1]), capture_directory=captures
    )
    plan = compile_plan(source.topology, Request("reduce-scatter", 2))
    saved_xml = export_commscheduler_xml(plan, protocol="LL128", channels=2, inplace=True)

    migration = migrate_fabric_xml(saved_xml, source, target)
    ranks, width = source.topology.ranks, 3
    count = 2 * width
    source_inputs = tuple(
        tuple(rank * 1000 - 7 * offset for offset in range(ranks * count))
        for rank in range(ranks)
    )
    inputs = migration.pack_inputs(source_inputs, elements_per_chunk=width)
    query = CatalogQuery("reduce-scatter", ranks, count, 4, inplace=True, dtype="int32")
    replay = replay_runtime_message(read_commscheduler_xml(migration.xml), query, inputs)
    restored = migration.restore_replay(replay)
    expected_origins = tuple(
        tuple(
            tuple(Slot(source_rank, index) for source_rank in range(ranks))
            for index in range(rank * count, (rank + 1) * count)
        )
        for rank in range(ranks)
    )
    expected_values = tuple(
        tuple(
            sum(source_inputs[slot.rank][slot.index] for slot in cell) for cell in row
        )
        for row in expected_origins
    )
    if (restored.values, restored.origins) != (expected_values, expected_origins):
        raise ValueError("relocated ReduceScatter differs from the reference sum")
    print(
        json.dumps(
            {
                "source_to_target": migration.source_to_target,
                "protocol": migration.stats.protocol,
                "channels": migration.stats.channels,
                "inplace": migration.stats.inplace,
                "source_rank_zero": restored.values[0],
                "checked_values": sum(map(len, restored.values)),
                "checked_contributors": sum(
                    len(cell) for row in restored.origins for cell in row
                ),
            }
        )
    )


if __name__ == "__main__":
    main()
