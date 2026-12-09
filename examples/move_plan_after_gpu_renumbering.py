# Licensed under the MIT License.

"""Use stable UUIDs to move an existing AllToAll after GPU indices change."""

import json
from pathlib import Path

from commscheduler import (
    Request,
    Slot,
    compile_plan,
    export_commscheduler_xml,
    load_fabric_layout,
    migrate_fabric_plan,
    read_commscheduler_xml,
    verify_runtime_replay,
)

_CAPTURES = Path(__file__).resolve().with_name("gpu-renumbering")


def main():
    before = load_fabric_layout(_CAPTURES / "before.json")
    after = load_fabric_layout(_CAPTURES / "after.json")
    original = compile_plan(before.topology, Request("alltoall", 1))
    migration = migrate_fabric_plan(original, before, after)
    ranks = before.topology.ranks
    width = 2
    inputs = tuple(
        tuple(rank * 100 + index for index in range(ranks * width))
        for rank in range(ranks)
    )
    program = read_commscheduler_xml(export_commscheduler_xml(migration.plan))
    replay = verify_runtime_replay(
        migration.plan,
        program,
        migration.pack_inputs(inputs, elements_per_chunk=width),
        dtype="int32",
        elements_per_chunk=width,
    )
    restored = migration.restore_replay(replay.runtime)
    expected_origins = tuple(
        tuple(
            (Slot(source, target * width + lane),)
            for source in range(ranks)
            for lane in range(width)
        )
        for target in range(ranks)
    )
    expected_values = tuple(
        tuple(inputs[origin.rank][origin.index] for (origin,) in row)
        for row in expected_origins
    )
    if (restored.values, restored.origins) != (expected_values, expected_origins):
        raise ValueError("restored AllToAll differs from the original caller layout")
    print(
        json.dumps(
            {
                "source_to_target": migration.source_to_target,
                "leader_ranks": (before.groups[0].leader, after.groups[0].leader),
                "rounds": len(migration.plan.rounds),
                "restored_values": restored.values,
                "checked_origins": sum(map(len, restored.origins)),
            }
        )
    )


if __name__ == "__main__":
    main()
