# Licensed under the MIT License.

"""Route a new broadcast around a checkpoint's reserved transfer."""

import json
from pathlib import Path

from commscheduler import (
    compile_joint_workload,
    export_commscheduler_xml,
    pad_custom_plan,
    read_joint_workload,
    read_commscheduler_xml,
    replay_padded_message,
    validate_workload,
)


def main():
    manifest = Path(__file__).resolve().with_name("workload-reserved-egress.json")
    topology, jobs = read_joint_workload(json.loads(manifest.read_text()))
    schedule = compile_joint_workload(topology, jobs, max_rounds=2)
    stats = validate_workload(schedule)
    padded = pad_custom_plan(schedule.plan)
    runtime = read_commscheduler_xml(export_commscheduler_xml(padded.plan))
    result = replay_padded_message(padded.layout, runtime, ((31,), (73,), (), ()))
    print(
        json.dumps(
            {
                "rounds": stats.schedule.rounds,
                "reserved_jobs": schedule.reserved_jobs,
                "outputs": result.values,
            }
        )
    )


if __name__ == "__main__":
    main()
