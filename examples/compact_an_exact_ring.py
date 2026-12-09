# Licensed under the MIT License.

"""Export a round-optimal AllGather ring with a one-chunk link capacity."""

import json

from commscheduler import (
    Request,
    Slot,
    Topology,
    compile_plan,
    export_commscheduler_xml,
    read_commscheduler_xml,
    validate,
    verify_runtime_replay,
)


def main():
    ranks, chunks = 4, 2
    topology = Topology.preset("ring", ranks)
    plan = compile_plan(
        topology, Request("allgather", chunks), routing="exact", max_rounds=6
    )
    ordinary = read_commscheduler_xml(export_commscheduler_xml(plan, protocol="LL128"))
    compact = read_commscheduler_xml(
        export_commscheduler_xml(plan, protocol="LL128", compact=True, max_scratch_bytes=0)
    )
    inputs = tuple((rank * 10, rank * 10 + 1) for rank in range(ranks))
    result = verify_runtime_replay(plan, compact, inputs, dtype="int32").runtime
    expected = tuple(value for row in inputs for value in row)
    origins = tuple(
        (Slot(rank, offset),) for rank in range(ranks) for offset in range(chunks)
    )
    if result.values != (expected,) * ranks or result.origins != (origins,) * ranks:
        raise ValueError("native block compaction changed the AllGather result")
    stats = validate(plan)
    print(
        json.dumps(
            {
                "model_rounds": stats.rounds,
                "transfers": stats.transfers,
                "ordinary_blocks": ordinary.stats.threadblocks,
                "compact_blocks": compact.stats.threadblocks,
                "scratch_chunks": compact.stats.scratch_chunks,
                "checked_origins": sum(map(len, result.origins)),
            }
        )
    )


if __name__ == "__main__":
    main()
