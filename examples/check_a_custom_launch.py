# Licensed under the MIT License.

"""Check a fixed-count custom delivery through a rank without logical buffers."""

import json
from dataclasses import asdict

from commscheduler import (
    CustomRequest,
    Link,
    Slot,
    Topology,
    compile_plan,
    export_commscheduler_xml,
    inspect_custom_launch,
    read_commscheduler_xml,
    verify_runtime_replay,
)


def main():
    topology = Topology(3, (Link(2, 1), Link(1, 0)))
    request = CustomRequest((0, 0, 2), (((Slot(2, 0),), (Slot(2, 1),)), (), ()))
    plan = compile_plan(topology, request)
    program = read_commscheduler_xml(export_commscheduler_xml(plan, max_bytes=49))
    values = (17, -9, 21, -13)
    report = inspect_custom_launch(
        program, request, count=len(values), dtype="int32", topology=topology
    )
    checked = verify_runtime_replay(
        plan,
        program,
        ((), (), values),
        dtype="int32",
        elements_per_chunk=report.elements_per_chunk,
    ).runtime
    expected_origins = tuple((Slot(2, offset),) for offset in range(len(values)))
    if checked.values != (values, (), ()) or checked.origins != (
        expected_origins,
        (),
        (),
    ):
        raise ValueError("the custom delivery differs from the original input")
    print(
        json.dumps(
            {
                "count": report.count,
                "message_bytes": report.message_bytes,
                "by_rank": [asdict(rank) for rank in report.by_rank],
                "received_values": checked.values[0],
                "checked_origins": len(checked.origins[0]),
            }
        )
    )


if __name__ == "__main__":
    main()
