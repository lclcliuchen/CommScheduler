# Licensed under the MIT License.

"""Move an AllToAll to reranked hosts and recover its logical output order."""

import json
from pathlib import Path

from commscheduler import (
    compile_distributed_alltoall,
    expand_plan_instances,
    export_commscheduler_xml,
    migrate_fabric_plan,
    read_fabric_layout,
    read_commscheduler_xml,
    replay_plan,
    verify_runtime_replay,
)


def main():
    bundle = Path(__file__).resolve().parent / "fabric-two-hosts"
    layout = json.loads((bundle / "layout.json").read_text(encoding="utf-8"))
    source = read_fabric_layout(layout, capture_directory=bundle)
    target = read_fabric_layout(
        dict(layout, hosts=layout["hosts"][::-1]), capture_directory=bundle
    )
    plan = compile_distributed_alltoall(source.topology, source.groups).plan
    migration = migrate_fabric_plan(plan, source, target)
    ranks = source.topology.ranks
    inputs = tuple(
        tuple(100 * rank + offset for offset in range(ranks * 2))
        for rank in range(ranks)
    )

    physical_plan = expand_plan_instances(migration.plan, 2, layout="blocked")
    runtime = read_commscheduler_xml(export_commscheduler_xml(physical_plan, channels=2))
    moved = migration.pack_inputs(inputs, elements_per_chunk=2)
    checked = verify_runtime_replay(
        migration.plan, runtime, moved, dtype="int32", elements_per_chunk=2
    )
    restored = migration.restore_replay(checked.runtime)
    original = replay_plan(plan, inputs, dtype="int32", elements_per_chunk=2)
    if restored.values != original.values or restored.origins != original.origins:
        raise ValueError("migrated exchange diverged from the original rank order")
    print(
        json.dumps(
            {
                "source_to_target": migration.source_to_target,
                "target_rank_zero_input": moved[0],
                "runtime_loop_chunks": runtime.stats.chunks_per_loop,
                "source_rank_zero_output": restored.values[0],
                "checked_origins": sum(map(len, restored.origins)),
            }
        )
    )


if __name__ == "__main__":
    main()
