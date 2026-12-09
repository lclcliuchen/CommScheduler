# Licensed under the MIT License.

"""Prepare typed collective programs within one communicator scratch budget."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as XML

from commscheduler import (
    CatalogQuery,
    Request,
    Slot,
    Topology,
    compile_plan,
    export_commscheduler_xml,
    inspect_stock_launch,
    load_runtime_catalog,
    replay_runtime_message,
)
from commscheduler.catalog_compaction import write_compact_catalog
from commscheduler.catalog_memory import catalog_scratch


def _save_catalog(folder, plan):
    rows = []
    for name, protocol, inplace, channels, dtype, minimum, maximum in (
        ("control", "Simple", False, 2, "int32", 0, 65),
        ("snapshot", "LL128", True, 1, "float32", 512, 513),
    ):
        document = export_commscheduler_xml(
            plan,
            protocol=protocol,
            inplace=inplace,
            compact=inplace,
            channels=channels,
            max_bytes=1 << 20,
        )
        root = XML.fromstring(document)
        root.set("name", f"three-rank-{name}-allreduce")
        payload = XML.tostring(root, encoding="utf-8")
        asset = folder / f"{name}.xml"
        asset.write_bytes(payload)
        rows.append(
            {
                "id": name,
                "xml": asset.name,
                "sha256": sha256(payload).hexdigest(),
                "min_bytes": minimum,
                "max_bytes": maximum,
                "dtypes": [dtype],
            }
        )
    manifest = folder / "catalog.json"
    manifest.write_text(
        json.dumps({"format": "commscheduler.runtime-catalog/v2", "entries": rows}),
        encoding="utf-8",
    )
    return manifest


def _check_call(initial, deployed, query):
    entry = deployed.select(query)
    if entry is None:
        raise ValueError("the compact catalog lost a required call")
    launch = inspect_stock_launch(entry.program, query)
    inputs = tuple(
        tuple(rank * 67 - index for index in range(query.count))
        for rank in range(query.ranks)
    )
    sums = tuple(sum(column) for column in zip(*inputs, strict=True))
    contributors = tuple(
        tuple(Slot(rank, index) for rank in range(query.ranks))
        for index in range(query.count)
    )
    before = replay_runtime_message(initial, query, inputs)
    after = replay_runtime_message(deployed, query, inputs)
    if (
        before != after
        or after.values != (sums,) * query.ranks
        or after.origins != (contributors,) * query.ranks
    ):
        raise ValueError("the deployed program changed a value or its contributors")
    return {
        "entry": entry.id,
        "protocol": launch.protocol,
        "message_bytes": launch.message_bytes,
        "rank_zero_buffers": launch.by_rank[0].allocation_bytes,
        "rank_zero_scratch_bytes": launch.by_rank[0].scratch_bytes,
        "checked_values": sum(map(len, after.values)),
        "checked_contributors": sum(len(cell) for row in after.origins for cell in row),
    }


def main():
    graph = Topology.preset("ring", 3)
    plan = compile_plan(graph, Request("allreduce", 2))
    limit = 100
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        original = _save_catalog(folder, plan)
        initial = load_runtime_catalog(original)
        (before,) = catalog_scratch(initial, ranks=3, max_scratch_bytes=limit)
        result = write_compact_catalog(
            original, folder / "deployment", max_scratch_bytes=limit
        )
        deployed = load_runtime_catalog(result)
        (after,) = catalog_scratch(deployed, ranks=3, max_scratch_bytes=limit)
        if before.fits or not after.fits:
            raise ValueError("the scratch cap should require the tighter registrations")
        calls = (
            CatalogQuery("allreduce", 3, 4, 4, dtype="int32", topology=graph),
            CatalogQuery(
                "allreduce", 3, 128, 4, dtype="float32", inplace=True, topology=graph
            ),
        )
        print(
            json.dumps(
                {
                    "scratch_limit_per_rank": limit,
                    "registered_before": [
                        rank.reserved_bytes for rank in before.by_rank
                    ],
                    "registered_after": [rank.reserved_bytes for rank in after.by_rank],
                    "calls": [_check_call(initial, deployed, query) for query in calls],
                }
            )
        )


if __name__ == "__main__":
    main()
