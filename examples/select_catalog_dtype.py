# Licensed under the MIT License.

"""Load same-size XML entries with distinct datatype eligibility."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from commscheduler import (
    CatalogQuery,
    Request,
    Topology,
    compile_plan,
    export_commscheduler_xml,
    load_runtime_catalog,
    replay_runtime_message,
)


def main():
    plan = compile_plan(Topology.preset("line", 2), Request("allreduce", 1))
    protocols = {"float16": "LL128", "bfloat16": "Simple"}
    with TemporaryDirectory() as directory:
        root = Path(directory)
        entries = []
        for dtype, protocol in protocols.items():
            filename = f"{dtype}.xml"
            xml = export_commscheduler_xml(plan, protocol=protocol).encode()
            (root / filename).write_bytes(xml)
            entries.append(
                {
                    "id": dtype,
                    "xml": filename,
                    "sha256": sha256(xml).hexdigest(),
                    "dtypes": [dtype],
                }
            )
        manifest = root / "catalog.json"
        manifest.write_text(
            json.dumps({"format": "commscheduler.runtime-catalog/v2", "entries": entries})
        )
        catalog = load_runtime_catalog(manifest)

    inputs = ((1 + 2.0**-8,), (0.0,))
    result = {}
    for dtype in protocols:
        query = CatalogQuery("allreduce", 2, 1, 2, dtype=dtype)
        selected = catalog.select(query)
        if selected is None:
            raise RuntimeError(f"missing runtime program for {dtype}")
        observed = replay_runtime_message(catalog, query, inputs)
        result[dtype] = {
            "entry": selected.id,
            "protocol": selected.program.stats.protocol.value,
            "message_bytes": observed.message_bytes,
            "values": observed.values,
        }
    print(json.dumps(result))


if __name__ == "__main__":
    main()
