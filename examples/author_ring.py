# Licensed under the MIT License.

"""Compile a hand-authored ring and replay its compact CommScheduler XML."""

import json
from pathlib import Path

from commscheduler import (
    compile_program,
    export_commscheduler_xml,
    read_commscheduler_xml,
    read_program,
    replay_runtime_program,
    validate,
)
from commscheduler.io import read_topology


def main():
    folder = Path(__file__).resolve().parent
    topology = read_topology(
        json.loads((folder / "ring-shared-topology.json").read_text())
    )
    program = read_program(json.loads((folder / "ring-program.json").read_text()))
    plan = compile_program(topology, program)
    stats = validate(plan)
    runtime = read_commscheduler_xml(export_commscheduler_xml(plan, compact=True))
    inputs = ((2, 13, 41), (3, 17, 43), (5, 19, 47))
    result = replay_runtime_program(runtime, inputs)
    print(json.dumps({"rounds": stats.rounds, "outputs": result.values}))


if __name__ == "__main__":
    main()
