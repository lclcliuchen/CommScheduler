# Licensed under the MIT License.

"""Accumulate each ReduceScatter result in the owner's final output slot."""

import json

from commscheduler import (
    FusedReductionTrace,
    ReceiveReduce,
    Request,
    Slot,
    Topology,
    expand_fused_reduction,
    export_fused_reduction_xml,
    read_commscheduler_xml,
    verify_runtime_replay,
)


def main():
    ranks = 4
    current = tuple(Slot(owner, owner) for owner in range(ranks))
    steps = []
    for distance in range(1, ranks):
        next_slots = tuple(Slot(owner, ranks + distance - 1) for owner in range(ranks))
        steps.append(
            tuple(
                ReceiveReduce(
                    owner,
                    Slot((owner + distance) % ranks, owner),
                    current[owner],
                    target,
                )
                for owner, target in enumerate(next_slots)
            )
        )
        current = next_slots
    trace = FusedReductionTrace(
        Topology.preset("complete", ranks),
        Request("reduce-scatter", 1),
        tuple(steps),
        tuple((slot.index,) for slot in current),
    )
    baseline = read_commscheduler_xml(export_fused_reduction_xml(trace))
    bounded = read_commscheduler_xml(
        export_fused_reduction_xml(
            trace, accumulate_in_output=True, max_scratch_slots=0
        )
    )
    inputs = tuple(
        tuple(rank * 10 + lane for lane in range(ranks)) for rank in range(ranks)
    )
    checked = verify_runtime_replay(
        expand_fused_reduction(trace), bounded, inputs, dtype="int32"
    )
    print(
        json.dumps(
            {
                "original_scratch_slots": baseline.stats.scratch_chunks,
                "output_accumulation_scratch_slots": bounded.stats.scratch_chunks,
                "values": checked.runtime.values,
                "contributors_per_scalar": len(checked.runtime.origins[0][0]),
            }
        )
    )


if __name__ == "__main__":
    main()
