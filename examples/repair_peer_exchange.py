# Licensed under the MIT License.

"""Repair a staged AllGather after peer access and communicator order change."""

import json
from pathlib import Path

from commscheduler import (
    FabricHost,
    FabricPlanMigration,
    Plan,
    Request,
    Slot,
    Transfer,
    compose_fabric,
    estimate_plan_cost,
    export_commscheduler_xml,
    load_fabric_layout,
    parse_nvidia_peer_access,
    parse_nvidia_smi_topology,
    project_fabric_performance_profile,
    read_fabric_performance_profile,
    read_commscheduler_xml,
    repair_fabric_plan,
    restrict_nvidia_peer_access,
    verify_runtime_replay,
)


def _original_plan(topology):
    return Plan(
        topology,
        Request("allgather", 1),
        (
            (
                Transfer(Slot(0, 0), Slot(1, 1)),
                Transfer(Slot(1, 0), Slot(2, 1)),
                Transfer(Slot(2, 0), Slot(1, 2)),
            ),
            (
                Transfer(Slot(0, 0), Slot(2, 2)),
                Transfer(Slot(1, 0), Slot(0, 1)),
                Transfer(Slot(2, 0), Slot(0, 2)),
            ),
        ),
        ((0, 1, 2), (1, 0, 2), (2, 1, 0)),
    )


def _fabric(snapshot):
    return compose_fabric(
        (FabricHost("right-host", snapshot.topology, snapshot.gpu_labels, "GPU7"),)
    )


def main():
    folder = Path(__file__).resolve().parent / "fabric-two-hosts"
    captured = parse_nvidia_smi_topology(
        (folder / "right.txt").read_text(encoding="utf-8")
    )
    report = parse_nvidia_peer_access(
        (folder / "right-peer-access.txt").read_text(encoding="utf-8")
    )
    source = _fabric(captured)
    reordered = captured.select_devices(("GPU1", "GPU7", "GPU4"))
    target = _fabric(restrict_nvidia_peer_access(reordered, (report,)))
    repair = repair_fabric_plan(
        _original_plan(source.topology),
        source,
        target,
        exact_suffix=True,
        max_rounds=3,
        max_extra_transfers=0,
    )
    alignment = FabricPlanMigration(repair.plan, repair.rank_mapping)
    program = read_commscheduler_xml(export_commscheduler_xml(repair.plan, inplace=True))
    inputs = ((11, 12), (21, 22), (31, 32))
    replayed = verify_runtime_replay(
        repair.plan,
        program,
        alignment.pack_inputs(inputs, elements_per_chunk=2),
        dtype="int32",
        elements_per_chunk=2,
    )
    restored = alignment.restore_replay(replayed.runtime)
    expected = tuple(value for row in inputs for value in row)
    if any(row != expected for row in restored.values):
        raise ValueError("repaired plan differs from the original AllGather")
    full = load_fabric_layout(folder / "layout.json")
    rates = read_fabric_performance_profile(
        full, json.loads((folder / "performance.json").read_text(encoding="utf-8"))
    )
    surviving_rates = project_fabric_performance_profile(
        full, target, rates, allow_removed_links=True
    )
    cost = estimate_plan_cost(repair.plan, surviving_rates, count=2, element_bytes=4)
    print(
        json.dumps(
            {
                "source_to_target": repair.rank_mapping,
                "preserved_rounds": repair.preserved_rounds,
                "repaired_rounds": len(repair.plan.rounds),
                "suffix_transfers": repair.optimality.suffix_transfers,
                "modeled_duration_ns": cost.duration_ns,
                "wire_bytes": cost.wire_bytes,
                "restored_values": restored.values,
                "checked_origins": sum(map(len, restored.origins)),
            }
        )
    )


if __name__ == "__main__":
    main()
