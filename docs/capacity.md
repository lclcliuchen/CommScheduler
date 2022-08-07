# Fit XML registrations into a scratch budget

[Catalog memory](memory.md) · [Runtime export](runtime.md) · [Project guide](../README.md)

Suppose rank 0 has 64 bytes for scratch and rank 1 has 31 bytes. The
[example catalog](../examples/runtime-catalog/catalog.json) reserves 128
and 64 bytes. Can both programs stay available for every call they accept?

```sh
msccl catalog-capacity examples/runtime-catalog/catalog.json \
  --ranks 2 --max-scratch-bytes 64 --rank-limit 1 31
```

Yes. The current manifest stops dispatch at 64 bytes. The XML used for
registration has a much larger exclusive maximum of 128 bytes.

| Program | Last eligible message | Tight XML maximum | Bytes on rank 0 | Bytes on rank 1 |
| --- | ---: | ---: | ---: | ---: |
| `wide` | 62 | 63 | 31 | 31 |
| `basic` | 63 | 64 | 64 | 0 |
| Shared peak after tightening | | | 64 | 31 |

This saves 64 bytes on rank 0 and 33 bytes on rank 1. Adding the savings
of the two programs would double count storage on rank 0. A 30-byte limit
on rank 1 would exclude a valid call to `wide`.

**Read the plan**

The command reads all XML assets and checks their digests. It leaves
the catalog intact. The suggested bounds preserve all eligible calls,
including lower-priority matches that may be selected by another protocol
or topology. These bounds apply to this manifest and this runtime version.
Keep the original XML for other manifests with different message ranges.

- `preserving_max_bytes` is the smallest exclusive XML upper bound that
  retains every eligible message of one program.
- `safe_max_bytes` is the largest upper bound allowed by arithmetic, the
  current XML maximum and the supplied limits. Setting it below
  `preserving_max_bytes` loses eligible messages.
- `blocking_ranks` names the ranks that would lose at least one message.
  An empty list means every rank can keep the full contract.
- `current_bytes`, `preserving_bytes` and `saved_bytes` describe shared
  allocation peaks by rank. An overflowing unsigned 64-bit product makes
  the corresponding reservation and savings unavailable (`null`).

Status 0 indicates feasible bounds. Status 1 indicates insufficient capacity
and still prints the full report. Status 2 means the input is invalid.
Recheck a rebuilt catalog with `catalog-memory` before loading its XML.

**Check alignment**

```python
from msccl import load_runtime_catalog
from msccl.catalog_capacity import entry_capacity, message_spans

catalog = load_runtime_catalog("examples/runtime-catalog/catalog.json")
wide, basic = catalog.entries
assert [span.last_bytes for span in message_spans(wide)] == [62, 60, 56, 48]
assert list(wide.compatible_message_bytes(4)) == [32, 40, 48, 56]
assert entry_capacity(wide, rank_limits={1: 30}).blocking_ranks == (1,)
assert entry_capacity(basic, rank_limits={1: 0}).fits
```

The aligned step in bytes is the scalar width times the least common
multiple of the rank multiplier and the number of chunks per loop. The
multiplier is the communicator size for AllGather, AllToAll and
ReduceScatter. A catalog that restricts scalar types uses those types
alone. Otherwise widths of 1, 2, 4 and 8 bytes are considered.

For a rank with `s` positive scratch slots and `c` chunks per loop, the
largest admissible XML maximum for a budget of `L` bytes is
`floor(min(2^64 − 1, (L + 1) × c − 1) / s)`. A rank with zero slots
imposes no additional bound. The calculation uses integer arithmetic,
so the exact boundary is preserved for large messages.
