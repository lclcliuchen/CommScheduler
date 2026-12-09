# Licensed under the MIT License.

"""Trade one round of latency for a faster steady broadcast cadence."""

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
    replay_padded_message,
    validate_pipeline,
)
from commscheduler.io import read_topology


def main():
    capture = Path(__file__).resolve().with_name("pipeline-shared-ends-topology.json")
    topology = read_topology(json.loads(capture.read_text()))
    source = compile_plan(topology, Request("broadcast", 1, root=0))
    latency_first = compile_pipeline(source, max_interval=3, max_latency=3)
    cadence_first = compile_pipeline(source, max_interval=3, max_latency=4)
    latency = validate_pipeline(cadence_first).latency
    batch = materialize_pipeline(cadence_first, 3)
    padded = pad_custom_plan(batch.plan)
    runtime = read_commscheduler_xml(export_commscheduler_xml(padded.plan))
    inputs = ((7, 11, 13), (), (), ())
    observed = replay_padded_message(padded.layout, runtime, inputs)
    print(
        json.dumps(
            {
                "interval_at_three_rounds": latency_first.interval,
                "chosen_interval": cadence_first.interval,
                "single_launch_latency": latency,
                "batch_rounds": len(batch.plan.rounds),
                "outputs": observed.values,
            }
        )
    )


if __name__ == "__main__":
    main()
