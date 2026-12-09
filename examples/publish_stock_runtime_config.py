# Licensed under the MIT License.

"""Publish two stock AllReduce windows under a per-rank scratch budget."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from commscheduler import (
    CatalogQuery,
    Slot,
    load_runtime_catalog,
    replay_runtime_message,
    write_native_config,
)
from commscheduler.catalog_compaction import write_compact_catalog
from commscheduler.catalog_memory import catalog_scratch


def publish(directory):
    source = Path(__file__).resolve().parent / "runtime-catalog/catalog.json"
    (old_memory,) = catalog_scratch(load_runtime_catalog(source), ranks=2)
    verified = write_compact_catalog(
        source, directory / "compact", max_scratch_bytes=64, rank_limits={1: 31}
    )
    catalog = load_runtime_catalog(verified)
    (new_memory,) = catalog_scratch(catalog, ranks=2)
    config = write_native_config(verified, directory / "registration")

    calls = []
    for count in (4, 8, 9):
        query = CatalogQuery("allreduce", 2, count, 4, dtype="int32")
        inputs = (tuple(range(count)), tuple(31 - lane for lane in range(count)))
        result = replay_runtime_message(catalog, query, inputs)
        values = ((31,) * count,) * 2
        origins = (tuple((Slot(0, lane), Slot(1, lane)) for lane in range(count)),) * 2
        if (result.values, result.origins) != (values, origins):
            raise ValueError("the published call range changed an AllReduce value")
        calls.append(
            {"count": count, "entry": result.catalog_id, "verified_outputs": 2 * count}
        )
    return {
        "catalog_entries_in_registration_order": [
            entry.id for entry in config.registrations
        ],
        "initial_peak_bytes_by_rank": [
            row.reserved_bytes for row in old_memory.by_rank
        ],
        "registered_peak_bytes_by_rank": [
            row.reserved_bytes for row in new_memory.by_rank
        ],
        "calls": calls,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory", type=Path, help="keep the configuration in a new directory"
    )
    args = parser.parse_args()
    if args.directory is None:
        with TemporaryDirectory() as folder:
            result = publish(Path(folder))
    else:
        args.directory.mkdir(mode=0o700)
        result = publish(args.directory)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
