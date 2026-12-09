# Licensed under the MIT License.

"""Replay typed per-rank files and publish a portable binary result."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from commscheduler import (
    RankBuffers,
    Request,
    Topology,
    compile_plan,
    export_commscheduler_xml,
    load_rank_buffers,
    read_commscheduler_xml,
    verify_runtime_replay,
    write_rank_buffers,
)


def main():
    plan = compile_plan(Topology.preset("line", 2), Request("allreduce", 1))
    runtime = read_commscheduler_xml(export_commscheduler_xml(plan, protocol="LL128"))
    with TemporaryDirectory() as folder:
        root = Path(folder)
        input_manifest = write_rank_buffers(
            RankBuffers("int32", "big", 2, ((1, -2), (17, 19))), root / "input"
        )
        inputs = load_rank_buffers(input_manifest)
        result = verify_runtime_replay(
            plan,
            runtime,
            inputs.values,
            elements_per_chunk=inputs.elements_per_chunk,
            dtype=inputs.dtype,
        )
        output_rows = RankBuffers(
            inputs.dtype, "little", inputs.elements_per_chunk, result.runtime.values
        )
        output = root / "output"
        manifest = write_rank_buffers(output_rows, output)
        values = load_rank_buffers(manifest).values
        print(
            json.dumps(
                {
                    "input_byte_order": inputs.byte_order,
                    "output_byte_order": output_rows.byte_order,
                    "rank_zero_bytes": (output / "rank-0.bin").read_bytes().hex(),
                    "values": values,
                }
            )
        )


if __name__ == "__main__":
    main()
