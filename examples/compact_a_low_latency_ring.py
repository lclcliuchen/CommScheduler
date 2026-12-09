# Licensed under the MIT License.

"""Export the same separate-buffer AllGather ring in LL and LL128."""

import json

from commscheduler import (
    Request,
    RuntimeProtocol,
    Slot,
    Topology,
    compile_plan,
    export_commscheduler_xml,
    read_commscheduler_xml,
    verify_runtime_replay,
)


def main():
    topology = Topology.preset("ring", 3, capacity=2)
    plan = compile_plan(topology, Request("allgather", 2))
    inputs = ((17, -3), (23, 9), (-13, 41))
    values = tuple(value for row in inputs for value in row)
    origins = tuple((Slot(rank, offset),) for rank in range(3) for offset in range(2))
    results = {}
    for protocol in (RuntimeProtocol.LL, RuntimeProtocol.LL128):
        ordinary = read_commscheduler_xml(export_commscheduler_xml(plan, protocol=protocol))
        xml = export_commscheduler_xml(
            plan, protocol=protocol, compact=True, max_scratch_slots=0
        )
        compact = read_commscheduler_xml(xml)
        replay = verify_runtime_replay(plan, compact, inputs, dtype="int32").runtime
        if replay.values != (values,) * 3 or replay.origins != (origins,) * 3:
            raise ValueError(
                "the compact ring changed the gathered values or input offsets"
            )
        results[protocol.value] = {
            "ordinary_blocks": ordinary.stats.threadblocks,
            "compact_blocks": compact.stats.threadblocks,
            "scratch_chunks": compact.stats.scratch_chunks,
        }
    print(
        json.dumps(
            {
                "values": values,
                "checked_origins_per_protocol": 3 * len(origins),
                "protocols": results,
            }
        )
    )


if __name__ == "__main__":
    main()
