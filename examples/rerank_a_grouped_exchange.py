# Licensed under the MIT License.

"""Move a grouped, relayed AllToAll across an interleaved rank order."""

import json

from commscheduler import (
    CatalogQuery,
    FabricHost,
    FabricLink,
    RankLocation,
    Request,
    Slot,
    Topology,
    compile_plan,
    compose_fabric,
    export_commscheduler_xml,
    inspect_runtime_traffic,
    migrate_fabric_xml,
    read_commscheduler_xml,
    replay_runtime_message,
    select_fabric_devices,
)


def main():
    local = Topology.preset("line", 2, capacity=3)
    hosts = (
        FabricHost("rack-a", local, ("GPU0", "GPU1"), "GPU1"),
        FabricHost("rack-b", local, ("GPU2", "GPU3"), "GPU2"),
    )
    relay_a, relay_b = RankLocation("rack-a", "GPU1"), RankLocation("rack-b", "GPU2")
    before = compose_fabric(
        hosts, (FabricLink(relay_a, relay_b, 3, 5), FabricLink(relay_b, relay_a, 3, 9))
    )
    after = select_fabric_devices(before, before.locations[-1:] + before.locations[:-1])
    plan = compile_plan(before.topology, Request("alltoall", 1))
    initial = export_commscheduler_xml(plan, protocol="LL128", batch=True)
    moved = migrate_fabric_xml(initial, before, after, split_batches=True)
    selective = migrate_fabric_xml(initial, before, after, split_crossings=True)

    width, ranks = 2, before.topology.ranks
    source_inputs = tuple(
        tuple(rank * 100 + offset for offset in range(ranks * width))
        for rank in range(ranks)
    )
    query = CatalogQuery(
        "alltoall", ranks, width, 4, dtype="int32", topology=after.topology
    )
    expected_origins = tuple(
        tuple(
            (Slot(source, target * width + lane),)
            for source in range(ranks)
            for lane in range(width)
        )
        for target in range(ranks)
    )
    expected_values = tuple(
        tuple(source_inputs[slot.rank][slot.index] for (slot,) in row)
        for row in expected_origins
    )
    old_query = CatalogQuery(
        "alltoall", ranks, width, 4, dtype="int32", topology=before.topology
    )
    old_traffic = inspect_runtime_traffic(read_commscheduler_xml(initial), old_query)
    steps = []
    for relocation in (moved, selective):
        inputs = relocation.pack_inputs(source_inputs, elements_per_chunk=width)
        program = read_commscheduler_xml(relocation.xml)
        output = relocation.restore_replay(
            replay_runtime_message(program, query, inputs)
        )
        if (output.values, output.origins) != (expected_values, expected_origins):
            raise ValueError(
                "rank relocation changed an AllToAll value or source offset"
            )
        traffic = inspect_runtime_traffic(program, query)
        if traffic.total_payload_bytes != old_traffic.total_payload_bytes:
            raise ValueError("rank relocation changed the total directed payload")
        steps.append(sum(peer.proxy_steps for peer in traffic.by_peer))
    print(
        json.dumps(
            {
                "source_to_target": moved.source_to_target,
                "split_instructions": moved.split_instructions,
                "selective_split_instructions": selective.split_instructions,
                "payload_bytes": old_traffic.total_payload_bytes,
                "proxy_steps_before": sum(
                    peer.proxy_steps for peer in old_traffic.by_peer
                ),
                "proxy_steps_after": steps[0],
                "selective_proxy_steps_after": steps[1],
                "checked_scalar_positions": sum(map(len, expected_values)),
            }
        )
    )


if __name__ == "__main__":
    main()
