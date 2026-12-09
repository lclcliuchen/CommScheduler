# Check scratch memory before registration

[Project guide](../README.md) · [Runtime XML](runtime.md) · [Replay](replay.md)

An XML catalog can contain several algorithms for one communicator size.
The pinned CommScheduler runtime can reuse a scratch buffer across these algorithms.
Size that buffer independently for every rank. A lower-priority program can
still determine the reservation, even when a higher-priority program wins
the call you plan to run.

From the source root, inspect the [two-rank catalog](../examples/runtime-catalog/catalog.json).

```sh
commscheduler catalog-memory examples/runtime-catalog/catalog.json --ranks 2 \
  --max-scratch-bytes 128 --rank-limit 1 64
```

The report identifies each entry by its ID and XML SHA-256.
The last two columns correspond to the two entries in `reserved_bytes`.

| Program | XML maximum | Chunks per loop | Rank 0 | Rank 1 |
| --- | ---: | ---: | ---: | ---: |
| `wide` | 128 | 2 | 64 | 64 |
| `basic` | 128 | 1 | 128 | 0 |
| Shared allocation | | | 128 | 64 |

The total for one communicator is 192 bytes. The program with the largest
reservation differs by rank. The 64-byte selection boundary in the manifest
does not reduce the 128-byte XML maximum used for registration.

**How to read the report**

- `entries` records the XML maximum, the effective exclusive selection
  limit, the scratch chunks per rank and the registered sizes.
- `by_rank` lists each maximum and all programs that reach it. An omitted
  limit appears as `null`. A shared limit and a rank limit both apply, so
  the smaller one determines `excess_bytes`.
- `communicators` separates different rank counts. Omit `--ranks` to see
  all sizes. Supplying individual rank limits requires one explicit size.
- The command writes JSON to stdout. Status 0 means the limits hold. Status
  1 means at least one rank exceeds its limit and the report includes all
  deficits. Status 2 indicates invalid arguments, assets or native arithmetic.
  All XML hashes are checked before a rank-count filter is applied.

**Compare one invocation**

```python
from commscheduler import CatalogQuery, load_runtime_catalog
from commscheduler.catalog_memory import call_scratch, catalog_scratch

catalog = load_runtime_catalog("examples/runtime-catalog/catalog.json")
group, = catalog_scratch(catalog, ranks=2, max_scratch_bytes=128)
assert group.total_reserved_bytes == 192
call = call_scratch(catalog, CatalogQuery("allreduce", 2, 8, 4))
assert call.entry.id == "wide"
assert call.message_bytes == 32 and call.required_bytes == (16, 16)
assert call_scratch(catalog, CatalogQuery("allreduce", 2, 16, 4)) is None
```

Registration uses `floor(maxBytes × scratch_chunks / chunks_per_loop)`.
The multiplication must fit the native unsigned 64-bit size before division.
An invocation uses its aligned message size instead of `maxBytes`. A return
value of `None` means that no program matched. A selected program requiring
zero scratch has explicit zero entries.

These numbers cover scratch reservations only. Account separately for input
and output buffers, transport storage, allocator overhead and any other
communicators resident at the same time.
