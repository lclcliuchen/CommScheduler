# Licensed under the MIT License.

"""Move a grouped, relayed AllToAll across an interleaved rank order."""

import json

from msccl import (
    CatalogQuery,
    FabricHost,
    FabricLink,
    RankLocation,
    Request,
    Slot,
    Topology,
    compile_plan,
    compose_fabric,
    export_msccl_xml,
    inspect_runtime_traffic,
    migrate_fabric_xml,
    read_msccl_xml,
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
    initial = export_msccl_xml(plan, protocol="LL128", batch=True)
    moved = migrate_fabric_xml(initial, before, after, split_batches=True)

    width, ranks = 2, 4
    source_inputs = tuple(
        tuple(rank * 100 + offset for offset in range(ranks * width))
        for rank in range(ranks)
    )
    inputs = moved.pack_inputs(source_inputs, elements_per_chunk=width)
    source_program, target_program = read_msccl_xml(initial), read_msccl_xml(moved.xml)
    query = CatalogQuery(
        "alltoall", ranks, width, 4, dtype="int32", topology=after.topology
    )
    output = moved.restore_replay(replay_runtime_message(target_program, query, inputs))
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
    if (output.values, output.origins) != (expected_values, expected_origins):
        raise ValueError("rank relocation changed an AllToAll value or source offset")

    old_query = CatalogQuery(
        "alltoall", ranks, width, 4, dtype="int32", topology=before.topology
    )
    old_traffic = inspect_runtime_traffic(source_program, old_query)
    new_traffic = inspect_runtime_traffic(target_program, query)
    if old_traffic.total_payload_bytes != new_traffic.total_payload_bytes:
        raise ValueError("rank relocation changed the total directed payload")
    print(
        json.dumps(
            {
                "source_to_target": moved.source_to_target,
                "split_instructions": moved.split_instructions,
                "payload_bytes": new_traffic.total_payload_bytes,
                "proxy_steps_before": sum(
                    peer.proxy_steps for peer in old_traffic.by_peer
                ),
                "proxy_steps_after": sum(
                    peer.proxy_steps for peer in new_traffic.by_peer
                ),
                "checked_scalar_positions": sum(map(len, output.values)),
            }
        )
    )


if __name__ == "__main__":
    main()
