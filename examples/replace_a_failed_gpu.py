# Licensed under the MIT License.

"""Repair a broadcast after replacing one GPU and changing the host order."""

import json
from dataclasses import replace
from pathlib import Path

from msccl import (
    FabricPlanMigration,
    RankLocation,
    Slot,
    export_msccl_xml,
    load_fabric_layout,
    read_msccl_xml,
    repair_fabric_plan,
    stock_request,
    verify_runtime_replay,
)
from msccl.io import read_plan

_FIXTURE = Path(__file__).resolve().with_name("fabric-spare")


def main():
    original = read_plan(
        json.loads((_FIXTURE / "original-plan.json").read_text(encoding="utf-8"))
    )
    before = load_fabric_layout(_FIXTURE / "source-layout.json")
    after = load_fabric_layout(_FIXTURE / "spare-layout.json")
    result = repair_fabric_plan(
        original,
        before,
        after,
        replacements=(
            (RankLocation("right", "GPU-retired"), RankLocation("right", "GPU-spare")),
        ),
        exact_suffix=True,
        max_rounds=3,
        max_extra_transfers=0,
    )
    migration = FabricPlanMigration(result.plan, result.rank_mapping)
    moved_root = result.plan.request.root
    # The legacy XML selector lacks a root filter. Export the explicit layout under custom.
    explicit = replace(
        result.plan,
        request=stock_request(
            "multiroot-broadcast",
            after.topology.ranks,
            original.request.chunks,
            roots=(moved_root,),
        ),
    )
    values = (11, -4, 37, -26)
    packed = migration.pack_inputs((values, (), (), ()), elements_per_chunk=2)
    program = read_msccl_xml(export_msccl_xml(explicit))
    replayed = verify_runtime_replay(
        explicit, program, packed, dtype="int32", elements_per_chunk=2
    )
    restored = migration.restore_replay(replayed.runtime)
    origins = tuple((Slot(0, index),) for index in range(len(values)))
    if (restored.values, restored.origins) != ((values,) * 4, (origins,) * 4):
        raise ValueError(
            "replacement broadcast differs from the original caller layout"
        )
    print(
        json.dumps(
            {
                "source_to_target": result.rank_mapping,
                "broadcast_root": moved_root,
                "preserved_rounds": result.preserved_rounds,
                "repaired_rounds": len(result.plan.rounds),
                "suffix_transfers": result.optimality.suffix_transfers,
                "restored_values": restored.values,
                "checked_origins": sum(map(len, restored.origins)),
            }
        )
    )


if __name__ == "__main__":
    main()
