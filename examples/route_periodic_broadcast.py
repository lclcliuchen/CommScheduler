# Licensed under the MIT License.

"""Choose a broadcast relay for repeated launches at a fixed latency."""

import json
from pathlib import Path

from commscheduler import (
    Request,
    compile_pipeline,
    compile_plan,
    export_commscheduler_xml,
    materialize_pipeline,
    pad_custom_plan,
    read_commscheduler_xml,
    synthesize_pipeline,
    verify_runtime_replay,
)
from commscheduler.io import read_topology


def main():
    path = Path(__file__).resolve().with_name("pipeline-alternate-relay-topology.json")
    topology = read_topology(json.loads(path.read_text()))
    request = Request("broadcast", 1, root=0)
    fixed = compile_pipeline(
        compile_plan(topology, request), max_interval=2, max_latency=2
    )
    joint = synthesize_pipeline(topology, request, max_interval=2, max_latency=2)
    fixed_batch = materialize_pipeline(fixed, 3)
    joint_batch = materialize_pipeline(joint, 3)
    padded = pad_custom_plan(joint_batch.plan)
    runtime = read_commscheduler_xml(export_commscheduler_xml(padded.plan))
    values = ((7, 11, 13), (), (), ())
    result = verify_runtime_replay(
        joint_batch.plan, runtime, values, layout=padded.layout
    )
    relay = next(op.source.rank for op in joint.plan.rounds[-1] if op.target.rank == 3)
    print(
        json.dumps(
            {
                "fixed_interval": fixed.interval,
                "joint_interval": joint.interval,
                "fixed_batch_rounds": len(fixed_batch.plan.rounds),
                "joint_batch_rounds": result.reference.stats.rounds,
                "selected_relay": relay,
                "outputs": result.runtime.values,
            }
        )
    )


if __name__ == "__main__":
    main()
