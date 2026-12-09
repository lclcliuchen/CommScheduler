# Licensed under the MIT License.

"""Keep a broadcast's executable prefix after a directed link fails."""

import json
from pathlib import Path

from commscheduler import Request, Slot, compile_plan, replan_collective, replay_plan
from commscheduler.io import read_topology


def main():
    folder = Path(__file__).resolve().parent
    original_topology = read_topology(
        json.loads((folder / "replan-base-topology.json").read_text())
    )
    failed_topology = read_topology(
        json.loads((folder / "replan-failed-topology.json").read_text())
    )
    original = compile_plan(original_topology, Request("broadcast", 4, root=0))
    repair = replan_collective(original, failed_topology)
    inputs = ((11, 13, 17, 19), (), (), ())
    replay = replay_plan(repair.plan, inputs, dtype="int32")
    expected = tuple((Slot(0, index),) for index in range(len(inputs[0])))
    if replay.values != (inputs[0],) * 4 or replay.origins != (expected,) * 4:
        raise ValueError("repaired broadcast lost an original input value or offset")
    print(
        json.dumps(
            {
                "preserved_rounds": repair.preserved_rounds,
                "rounds": replay.stats.rounds,
                "outputs": replay.values,
                "checked_origins": sum(map(len, replay.origins)),
            }
        )
    )


if __name__ == "__main__":
    main()
