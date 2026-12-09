# Licensed under the MIT License.

"""Apply an in-place ReduceScatter and AllGather to the same caller buffers."""

import json
from array import array

from commscheduler import (
    CatalogQuery,
    Request,
    Slot,
    Topology,
    compile_plan,
    export_commscheduler_xml,
    read_commscheduler_xml,
    replay_runtime_message,
)


def main():
    ranks, chunks, local_count = 4, 2, 4
    total = ranks * local_count
    reduction = compile_plan(
        Topology.preset("complete", ranks, capacity=2),
        Request("reduce-scatter", chunks),
    )
    exchange = compile_plan(
        Topology.preset("ring", ranks, capacity=2), Request("allgather", chunks)
    )
    scatter, gather = (
        read_commscheduler_xml(
            export_commscheduler_xml(plan, inplace=True, compact=True, max_scratch_slots=0)
        )
        for plan in (reduction, exchange)
    )
    buffers = [
        array("i", (100 * rank + offset for offset in range(total)))
        for rank in range(ranks)
    ]
    shards = [
        memoryview(buffer)[rank * local_count : (rank + 1) * local_count]
        for rank, buffer in enumerate(buffers)
    ]
    reduced = replay_runtime_message(
        scatter,
        CatalogQuery("reduce_scatter", ranks, local_count, 4, inplace=True),
        tuple(tuple(buffer) for buffer in buffers),
        dtype="int32",
    )
    for shard, row in zip(shards, reduced.values, strict=True):
        shard[:] = array("i", row)
    exchanged = replay_runtime_message(
        gather,
        CatalogQuery("allgather", ranks, local_count, 4, inplace=True),
        tuple(tuple(shard) for shard in shards),
        dtype="int32",
    )
    for buffer, row in zip(buffers, exchanged.values, strict=True):
        buffer[:] = array("i", row)

    expected = tuple(600 + 4 * offset for offset in range(total))
    if any(tuple(buffer) != expected for buffer in buffers):
        raise ValueError("the caller buffers differ from the reference AllReduce")
    contributors = 0
    for row in exchanged.origins:
        for offset, owners in enumerate(row):
            origins = tuple(
                source
                for owner in owners
                for source in reduced.origins[owner.rank][owner.index]
            )
            if origins != tuple(Slot(rank, offset) for rank in range(ranks)):
                raise ValueError("the two stages lose original contributors")
            contributors += len(origins)
    print(
        json.dumps(
            {
                "scatter_scratch_slots": scatter.stats.scratch_chunks,
                "gather_scratch_slots": gather.stats.scratch_chunks,
                "rank_zero_buffer": buffers[0].tolist(),
                "checked_values": ranks * total,
                "checked_contributors": contributors,
            }
        )
    )


if __name__ == "__main__":
    main()
