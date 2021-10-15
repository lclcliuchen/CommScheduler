# Licensed under the MIT License.

"""Keep a broadcast's executable prefix after a directed link fails."""

import json
from pathlib import Path

from msccl import Request, compile_plan, replan_collective, simulate, validate
from msccl.io import read_topology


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
    checked = validate(repair.plan)
    inputs = ((11, 13, 17, 19), (), (), ())
    outputs = simulate(repair.plan, inputs)
    print(
        json.dumps(
            {
                "preserved_rounds": repair.preserved_rounds,
                "rounds": checked.rounds,
                "outputs": outputs,
            }
        )
    )


if __name__ == "__main__":
    main()
