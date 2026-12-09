# Licensed under the MIT License.

"""Move two qualified AllToAll programs and check both dispatch windows."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from commscheduler import (
    CatalogQuery,
    FabricHost,
    FabricLink,
    RankLocation,
    Request,
    Slot,
    Topology,
    compile_plan,
    compose_fabric,
    composed_fabric_document,
    export_commscheduler_xml,
    load_runtime_catalog,
    migrate_fabric_catalog,
    replay_runtime_message,
    select_fabric_devices,
)
from commscheduler.catalog import CATALOG_FORMAT


def write_json(path, document):
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def check_catalog_migration(directory):
    local = Topology.preset("line", 2, capacity=3)
    hosts = (
        FabricHost("rack-a", local, ("GPU0", "GPU1"), "GPU1"),
        FabricHost("rack-b", local, ("GPU2", "GPU3"), "GPU2"),
    )
    relay_a = RankLocation("rack-a", "GPU1")
    relay_b = RankLocation("rack-b", "GPU2")
    source = compose_fabric(
        hosts, (FabricLink(relay_a, relay_b, 3, 5), FabricLink(relay_b, relay_a, 3, 9))
    )
    target = select_fabric_devices(
        source, source.locations[-1:] + source.locations[:-1]
    )
    for name, fabric in (("source", source), ("target", target)):
        write_json(directory / f"{name}-fabric.json", composed_fabric_document(fabric))

    original = directory / "before"
    original.mkdir()
    rows = []
    plan = compile_plan(source.topology, Request("alltoall", 1))
    for name, protocol, batch, priority, window, dtypes in (
        ("fallback", "Simple", False, 0, (16, 97), ("int32", "float32")),
        ("low-latency", "LL128", True, 1, (32, 64), ("int32",)),
    ):
        asset = original / f"{name}.xml"
        document = export_commscheduler_xml(
            plan, protocol=protocol, batch=batch, max_bytes=128
        ).encode("utf-8")
        asset.write_bytes(document)
        rows.append(
            {
                "id": name,
                "xml": asset.name,
                "sha256": sha256(document).hexdigest(),
                "priority": priority,
                "min_bytes": window[0],
                "max_bytes": window[1],
                "dtypes": dtypes,
            }
        )
    source_catalog = original / "catalog.json"
    write_json(source_catalog, {"format": CATALOG_FORMAT, "entries": rows})
    migration = migrate_fabric_catalog(
        source_catalog, source, target, split_crossings=True
    )
    before = load_runtime_catalog(source_catalog)
    after = load_runtime_catalog(migration.write(directory / "after"))

    calls = []
    for dtype, count in (("int32", 1), ("int32", 2), ("int32", 4), ("float32", 3)):
        query = CatalogQuery(
            "alltoall", 4, count, 4, dtype=dtype, topology=source.topology
        )
        values = tuple(
            tuple(rank * 100 + lane for lane in range(4 * count)) for rank in range(4)
        )
        expected = replay_runtime_message(before, query, values)
        adapter = migration.programs[expected.catalog_id]
        observed = replay_runtime_message(
            after,
            migration.remap_query(query),
            adapter.pack_inputs(values, elements_per_chunk=count),
        )
        restored = adapter.restore_replay(observed)
        origins = tuple(
            tuple(
                (Slot(sender, receiver * count + lane),)
                for sender in range(4)
                for lane in range(count)
            )
            for receiver in range(4)
        )
        output = tuple(
            tuple(values[slot.rank][slot.index] for (slot,) in row) for row in origins
        )
        if (
            observed.catalog_id != expected.catalog_id
            or restored.values != output
            or restored.origins != origins
        ):
            raise ValueError(
                "catalog relocation changed dispatch or an AllToAll output"
            )
        if (expected.values, expected.origins) != (output, origins):
            raise ValueError("original catalog disagrees with the AllToAll reference")
        calls.append(
            {
                "dtype": dtype,
                "count": count,
                "selected": observed.catalog_id,
                "checked_values": 16 * count,
            }
        )
    return {
        "source_to_target": migration.source_to_target,
        "split_instructions": {
            name: program.split_instructions
            for name, program in migration.programs.items()
        },
        "calls": calls,
        "checked_values_and_origins": sum(call["checked_values"] for call in calls),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory", type=Path, help="save the example in a new directory"
    )
    args = parser.parse_args()
    if args.directory is None:
        with TemporaryDirectory() as folder:
            result = check_catalog_migration(Path(folder))
    else:
        args.directory.mkdir(mode=0o700)
        result = check_catalog_migration(args.directory)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
