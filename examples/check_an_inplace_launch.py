# Licensed under the MIT License.

"""Prepare aliased AllGather rank buffers for an aligned, two-grid LL call."""

import json
from struct import Struct

from commscheduler import (
    CatalogQuery,
    Request,
    Slot,
    Topology,
    compile_plan,
    export_commscheduler_xml,
    inspect_stock_launch,
    read_commscheduler_xml,
    replay_runtime_message,
)


def main():
    ranks, count, element_bytes = 3, 8_193, 4
    plan = compile_plan(Topology.preset("ring", ranks), Request("allgather", 1))
    query = CatalogQuery(
        "allgather", ranks, count, element_bytes, inplace=True, dtype="int32"
    )
    document = export_commscheduler_xml(
        plan,
        protocol="LL",
        inplace=True,
        compact=True,
        max_bytes=query.message_bytes + 1,
    )
    program = read_commscheduler_xml(document)
    launch = inspect_stock_launch(program, query)
    shard = Struct(f"<{count}i")
    inputs, origins = [], []
    for rank in launch.by_rank:
        buffer = bytearray(rank.allocation_bytes[0])
        values = tuple(rank.rank * 100_000 - index for index in range(count))
        shard.pack_into(buffer, rank.send_offset_bytes, *values)
        inputs.append(shard.unpack_from(buffer, rank.send_offset_bytes))
        origins.extend((Slot(rank.rank, index),) for index in range(count))

    observed = replay_runtime_message(program, query, inputs)
    expected = tuple(value for row in inputs for value in row)
    if (
        observed.values != (expected,) * ranks
        or observed.origins != (tuple(origins),) * ranks
    ):
        raise ValueError(
            "the alias layout lost a value or offset across LL grid iterations"
        )
    print(
        json.dumps(
            {
                "entry_point": launch.entry_point,
                "message_bytes": launch.message_bytes,
                "grid_iterations": observed.grid_iterations,
                "rank_send_offsets": [
                    rank.send_offset_bytes for rank in launch.by_rank
                ],
                "rank_buffer_bytes": [
                    rank.allocation_bytes[0] for rank in launch.by_rank
                ],
                "rank_scratch_bytes": [rank.scratch_bytes for rank in launch.by_rank],
                "checked_values_and_origins": sum(map(len, observed.values)),
            }
        )
    )


if __name__ == "__main__":
    main()
