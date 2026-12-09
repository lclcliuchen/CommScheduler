# Licensed under the MIT License.

"""Gather to repeated roots and recover uneven rank-local output buffers."""

import json

from commscheduler import (
    Topology,
    compile_plan,
    export_commscheduler_xml,
    pad_custom_plan,
    read_commscheduler_xml,
    replay_padded_message,
    stock_request,
)


def main():
    topology = Topology.preset("line", 3)
    request = stock_request("multiroot-gather", topology.ranks, roots=(2, 0, 2))
    plan = compile_plan(topology, request)
    padded = pad_custom_plan(plan)
    runtime = read_commscheduler_xml(export_commscheduler_xml(padded.plan))
    inputs = ((10, 11, 12), (20, 21, 22), (30, 31, 32))
    result = replay_padded_message(padded.layout, runtime, inputs)
    origins = [
        [[[source.rank, source.index] for source in cell] for cell in row]
        for row in result.origins
    ]
    print(json.dumps({"outputs": result.values, "origins": origins}))


if __name__ == "__main__":
    main()
