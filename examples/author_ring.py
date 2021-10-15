# Licensed under the MIT License.

"""Compile a hand-authored ring and replay its compact MSCCL XML."""

import json
from pathlib import Path

from msccl import (
    compile_program,
    export_msccl_xml,
    read_msccl_xml,
    read_program,
    simulate_runtime_program,
    validate,
)
from msccl.io import read_topology


def main():
    folder = Path(__file__).resolve().parent
    topology = read_topology(
        json.loads((folder / "ring-shared-topology.json").read_text())
    )
    program = read_program(json.loads((folder / "ring-program.json").read_text()))
    plan = compile_program(topology, program)
    stats = validate(plan)
    runtime = read_msccl_xml(export_msccl_xml(plan, compact=True))
    inputs = ((2, 13, 41), (3, 17, 43), (5, 19, 47))
    result = simulate_runtime_program(runtime, inputs)
    print(json.dumps({"rounds": stats.rounds, "outputs": result.values}))


if __name__ == "__main__":
    main()
