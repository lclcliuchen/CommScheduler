# Licensed under the MIT License.

"""Check the same AllReduce under binary32 and binary64 CPU arithmetic."""

import json

from commscheduler import (
    DType,
    Request,
    Topology,
    compile_plan,
    export_commscheduler_xml,
    read_commscheduler_xml,
    verify_runtime_replay,
)


def main():
    topology = Topology.preset("line", 2)
    plan = compile_plan(topology, Request("allreduce", 1))
    runtime = read_commscheduler_xml(export_commscheduler_xml(plan, protocol="LL128"))
    inputs = ((2**24, 2**24 + 2), (1, 1))
    results = {}
    for dtype in (DType.FLOAT32, DType.FLOAT64):
        checked = verify_runtime_replay(
            plan, runtime, inputs, elements_per_chunk=2, dtype=dtype
        )
        results[dtype.value] = {
            "message_bytes": checked.runtime.message_bytes,
            "values": checked.runtime.values,
        }
    print(json.dumps(results))


if __name__ == "__main__":
    main()
