# Licensed under the MIT License.

"""Verify one receive-sum with explicitly writable input on its owner rank."""

import json
from pathlib import Path

from commscheduler import (
    CustomRequest,
    Link,
    Slot,
    Topology,
    compile_plan,
    inspect_custom_launch,
    read_commscheduler_xml,
    verify_runtime_replay,
)


def main():
    xml = Path(__file__).resolve().with_name("mutable-custom-sum.xml").read_bytes()
    program = read_commscheduler_xml(xml, allow_input_writes=True)
    request = CustomRequest((1, 1), ((), ((Slot(0, 0), Slot(1, 0)),)))
    plan = compile_plan(Topology(2, (Link(0, 1),)), request)
    inputs = ((17, -3), (23, 9))
    call = inspect_custom_launch(
        program,
        request,
        count=2,
        dtype="int32",
        topology=plan.topology,
        allow_input_writes=True,
    )
    result = verify_runtime_replay(
        plan,
        program,
        inputs,
        dtype="int32",
        elements_per_chunk=call.elements_per_chunk,
        allow_input_writes=True,
    ).runtime
    expected_values = tuple(left + right for left, right in zip(*inputs, strict=True))
    expected_origins = tuple((Slot(0, offset), Slot(1, offset)) for offset in range(2))
    if result.values[1] != expected_values or result.origins[1] != expected_origins:
        raise ValueError("the receive-sum differs from the custom output contract")
    print(
        json.dumps(
            {
                "written_input_chunks": [
                    rank.written_input_chunks for rank in call.by_rank
                ],
                "scratch_bytes": [rank.scratch_bytes for rank in call.by_rank],
                "values": result.values,
                "checked_contributors": sum(len(cell) for cell in result.origins[1]),
            }
        )
    )


if __name__ == "__main__":
    main()
