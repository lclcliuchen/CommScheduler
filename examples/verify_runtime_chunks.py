# Licensed under the MIT License.

"""Verify a runtime AllReduce that divides the same message into smaller chunks."""

import json

from commscheduler import (
    Request,
    Topology,
    compile_plan,
    expand_plan_instances,
    export_commscheduler_xml,
    read_commscheduler_xml,
    verify_runtime_replay,
)


def main():
    topology = Topology.preset("line", 3)
    reference = compile_plan(topology, Request("allreduce", 1))
    runtime_plan = expand_plan_instances(reference, 2)
    runtime = read_commscheduler_xml(export_commscheduler_xml(runtime_plan, protocol="LL128"))
    inputs = ((2, 3, 5, 7), (11, 13, 17, 19), (23, 29, 31, 37))
    checked = verify_runtime_replay(reference, runtime, inputs, elements_per_chunk=4)
    print(
        json.dumps(
            {
                "reference_elements_per_chunk": checked.reference.elements_per_chunk,
                "runtime_elements_per_chunk": checked.runtime.elements_per_chunk,
                "values": checked.runtime.values,
                "contributors_per_scalar": len(checked.runtime.origins[0][0]),
            }
        )
    )


if __name__ == "__main__":
    main()
