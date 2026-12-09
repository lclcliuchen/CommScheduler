# Licensed under the MIT License.

"""Compare grouped and unit AllToAll peer work at four LL message sizes."""

import json

from commscheduler import (
    CatalogQuery,
    Request,
    Slot,
    Topology,
    compile_plan,
    export_commscheduler_xml,
    inspect_runtime_traffic,
    read_commscheduler_xml,
    replay_runtime_message,
)


def _check_exchange(programs, query):
    count = query.count
    inputs = tuple(
        tuple(rank * 1_000 + offset for offset in range(2 * count)) for rank in range(2)
    )
    sources = tuple(
        tuple(
            (Slot(sender, receiver * count + lane),)
            for sender in range(2)
            for lane in range(count)
        )
        for receiver in range(2)
    )
    expected = tuple(
        tuple(inputs[slot.rank][slot.index] for (slot,) in row) for row in sources
    )
    for program in programs:
        observed = replay_runtime_message(program, query, inputs)
        if (observed.values, observed.origins) != (expected, sources):
            raise ValueError(
                "a packet layout changed an AllToAll scalar or source offset"
            )
    return sum(map(len, expected))


def main():
    plan = compile_plan(Topology.preset("line", 2, capacity=3), Request("alltoall", 3))
    unit, grouped = (
        read_commscheduler_xml(
            export_commscheduler_xml(plan, protocol="LL", batch=batch, max_bytes=200_000)
        )
        for batch in (False, True)
    )
    reports = []
    for count in (24, 24_576, 24_579, 49_155):
        query = CatalogQuery("alltoall", 2, count, 2, dtype="float16")
        regular = inspect_runtime_traffic(unit, query)
        batched = inspect_runtime_traffic(grouped, query)
        if regular.total_payload_bytes != batched.total_payload_bytes:
            raise ValueError("instruction grouping changed the AllToAll payload")
        reports.append(
            {
                "message_bytes": query.message_bytes,
                "payload_bytes": batched.total_payload_bytes,
                "grid_iterations": batched.grid_iterations,
                "final_grid_bytes_per_chunk": batched.last_grid_chunk_bytes,
                "unit_proxy_steps": [peer.proxy_steps for peer in regular.by_peer],
                "grouped_proxy_steps": [peer.proxy_steps for peer in batched.by_peer],
            }
        )
    checked = _check_exchange(
        (unit, grouped), CatalogQuery("alltoall", 2, 24, 2, dtype="float16")
    )
    print(json.dumps({"checked_scalar_positions": checked, "traffic": reports}))


if __name__ == "__main__":
    main()
