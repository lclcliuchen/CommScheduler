# MSCCL Planner

MSCCL Planner compiles collective communication schedules for directed network topologies. You can inspect which links carry each chunk, verify the result symbolically, and run small numerical examples entirely on a CPU. It requires Python 3.11 or later and uses the standard library at runtime.

## Build and check a plan

```sh
python -m pip install .
msccl topology ring --ranks 3 --capacity 1 -o topology.json
msccl plan allreduce --topology topology.json --chunks 2 -o schedule.json
msccl check schedule.json
printf '%s\n' '[[1, 10], [2, 20], [3, 30]]' > inputs.json
msccl replay schedule.json --inputs inputs.json
msccl export schedule.json --format csv -o trace.csv
msccl export schedule.json --format dot -o links.dot
```

The CPU reference report gives `[[6, 60], [6, 60], [6, 60]]` in `values` and lists each output's original input offsets in `origins`. `check` reports round counts, transfers, local reductions, peak link load, and storage slots per rank. Output defaults to standard output. Use `python -m msccl` to run directly from a source checkout.

## Topology, rank placement, and repair

- <a name="topology-and-operation-formats"></a>[Topology and operation formats](docs/topology.md#topology-and-operation-formats)
- <a name="import-an-nvidia-topology-capture"></a>[Import an NVIDIA topology capture](docs/topology.md#import-an-nvidia-topology-capture)
- <a name="move-a-verified-plan-to-equivalent-ranks"></a>[Move a verified plan to equivalent ranks](docs/topology.md#move-a-verified-plan-to-equivalent-ranks)
- <a name="repair-a-schedule-after-a-topology-change"></a>[Repair a schedule after a topology change](docs/topology.md#repair-a-schedule-after-a-topology-change)

## Routing, proofs, and message sizes

- <a name="compare-routing-strategies"></a>[Compare routing strategies](docs/synthesis.md#compare-routing-strategies)
- <a name="prove-the-minimum-round-count"></a>[Prove the minimum round count](docs/synthesis.md#prove-the-minimum-round-count)
- <a name="inspect-certified-topology-bounds"></a>[Inspect certified topology bounds](docs/synthesis.md#inspect-certified-topology-bounds)
- <a name="prove-round-and-transfer-tradeoffs"></a>[Prove round and transfer tradeoffs](docs/synthesis.md#prove-round-and-transfer-tradeoffs)
- <a name="estimate-a-schedule-at-the-calls-message-size"></a>[Estimate a schedule at the call's message size](docs/synthesis.md#estimate-a-schedule-at-the-calls-message-size)
- <a name="synthesize-for-a-call-size"></a>[Synthesize for a call size](docs/synthesis.md#synthesize-for-a-call-size)
- <a name="synthesize-a-message-size-portfolio"></a>[Synthesize a message-size portfolio](docs/synthesis.md#synthesize-a-message-size-portfolio)

## Collective layouts and authored schedules

- <a name="collectives-and-chunk-order"></a>[Collectives and chunk order](docs/collectives.md#collectives-and-chunk-order)
- <a name="rooted-prefix-and-multiroot-collectives"></a>[Rooted, prefix, and multiroot collectives](docs/collectives.md#rooted-prefix-and-multiroot-collectives)
- <a name="define-a-custom-collective"></a>[Define a custom collective](docs/collectives.md#define-a-custom-collective)
- <a name="author-a-schedule"></a>[Author a schedule](docs/collectives.md#author-a-schedule)

## Multi-host collective planning

- <a name="plan-a-hierarchical-collective"></a>[Plan a hierarchical collective](docs/distributed.md#plan-a-hierarchical-collective)
- <a name="optimize-a-hierarchical-reduction"></a>[Optimize a hierarchical reduction](docs/distributed.md#optimize-a-hierarchical-reduction)
- <a name="fuse-peer-receives-with-local-sums"></a>[Fuse peer receives with local sums](docs/distributed.md#fuse-peer-receives-with-local-sums)
- <a name="budget-transfer-rounds-across-fused-steps"></a>[Budget transfer rounds across fused steps](docs/distributed.md#budget-transfer-rounds-across-fused-steps)
- <a name="limit-fabric-traffic-in-a-fused-reduction"></a>[Limit fabric traffic in a fused reduction](docs/distributed.md#limit-fabric-traffic-in-a-fused-reduction)
- <a name="compose-alltoall-across-hosts"></a>[Compose AllToAll across hosts](docs/distributed.md#compose-alltoall-across-hosts)
- <a name="prove-the-minimum-for-the-available-gateway-routes"></a>[Prove the minimum for the available gateway routes](docs/distributed.md#prove-the-minimum-for-the-available-gateway-routes)

## Repeated, staged, and concurrent collectives

- <a name="expand-plans-across-message-instances"></a>[Expand plans across message instances](docs/workloads.md#expand-plans-across-message-instances)
- <a name="repeat-a-collective-at-a-steady-launch-interval"></a>[Repeat a collective at a steady launch interval](docs/workloads.md#repeat-a-collective-at-a-steady-launch-interval)
- <a name="choose-routes-for-repeated-launches"></a>[Choose routes for repeated launches](docs/workloads.md#choose-routes-for-repeated-launches)
- <a name="compose-collective-stages"></a>[Compose collective stages](docs/workloads.md#compose-collective-stages)
- <a name="schedule-independent-collectives-together"></a>[Schedule independent collectives together](docs/workloads.md#schedule-independent-collectives-together)
- <a name="synthesize-routes-together"></a>[Synthesize routes together](docs/workloads.md#synthesize-routes-together)
- <a name="reserve-an-existing-schedule"></a>[Reserve an existing schedule](docs/workloads.md#reserve-an-existing-schedule)

## Python and verification

```python
from msccl import Request, Topology, compile_plan, replay_plan, validate

plan = compile_plan(Topology.preset("line", 3), Request("allgather", 1))
assert validate(plan).ranks == 3
assert replay_plan(plan, [[1], [2], [3]]).values == ((1, 2, 3),) * 3
```

Run these examples with `python examples/<script>.py` after installing the package. The examples marked exact use the `.[exact]` dependency. Each script prints its results as JSON.

| Script | Result |
| --- | --- |
| [author_ring.py](examples/author_ring.py) | Compile hand-authored transfers and sums, then replay compact XML. All three ranks get `[10, 49, 131]`. |
| [distribute_alltoall.py](examples/distribute_alltoall.py) | Plan a two-host exchange in five rounds and replay the transposed values (exact). |
| [fused_allreduce.py](examples/fused_allreduce.py) | Sum four ranks with two fabric transfers and replay the fused XML (exact). |
| [gather_with_padding.py](examples/gather_with_padding.py) | Gather to repeated roots with unequal output sizes, recovering logical values and input offsets from the packed XML. |
| [periodic_broadcast.py](examples/periodic_broadcast.py) | Trade one round of per-message latency for a shorter steady launch interval and replay three launches (exact). |
| [repair_broadcast.py](examples/repair_broadcast.py) | Remove a directed link and keep the first two executable rounds of a broadcast. |
| [replay_float_widths.py](examples/replay_float_widths.py) | Compare binary32 and binary64 rounding of the same aligned AllReduce. |
| [replay_rank_buffers.py](examples/replay_rank_buffers.py) | Read big-endian rank inputs, replay AllReduce, and verify the published little-endian results. |
| [reserve_checkpoint.py](examples/reserve_checkpoint.py) | Keep a checkpoint in its assigned round while routing a new broadcast through the other relay (exact). |
| [route_periodic_broadcast.py](examples/route_periodic_broadcast.py) | Choose a different relay to launch every round and verify the three repeated messages (exact). |
| [select_broadcast_route.py](examples/select_broadcast_route.py) | Use a one-round shortcut for 384 bytes and a two-round relay for 4,800 bytes under a configured cost profile. |
| [select_catalog_dtype.py](examples/select_catalog_dtype.py) | Load a catalog with equal-width FP16 and BF16 entries and check their selected protocols and values. |
| [verify_runtime_chunks.py](examples/verify_runtime_chunks.py) | Keep an AllReduce's values and input offsets while using smaller runtime XML chunks. |

Run `python -m unittest discover -s tests -v` for the offline suite.

To reproduce the CI coverage gate, install `coverage==7.18.0` and run `python -m coverage run -m unittest discover -s tests`, `python -m coverage combine`, and `python -m coverage report`. The gate requires 90% Python line coverage and includes subprocesses launched by CLI tests.

## Runtime XML export

- <a name="export-an-msccl-runtime-program"></a>[Export an MSCCL runtime program](docs/runtime.md#export-an-msccl-runtime-program)
- <a name="export-a-low-latency-xml-program"></a>[Export a low-latency XML program](docs/runtime.md#export-a-low-latency-xml-program)
- <a name="fuse-a-one-channel-program"></a>[Fuse a one-channel program](docs/runtime.md#fuse-a-one-channel-program)
- <a name="reuse-scratch-slots"></a>[Reuse scratch slots](docs/runtime.md#reuse-scratch-slots)
- <a name="export-an-asymmetric-collective-with-explicit-padding"></a>[Export an asymmetric collective with explicit padding](docs/runtime.md#export-an-asymmetric-collective-with-explicit-padding)

## Inspect and replay runtime XML

```sh
msccl check-xml schedule.xml
msccl replay-xml schedule.xml --inputs chunks.json -o runtime-results.json
```

The XML reader accepts allgather, alltoall, allreduce, and reduce-scatter.
`Simple` supports built-in in-place buffer layouts and batched sends and
receives. All three protocols support local copies and reductions and
single-chunk `rcs`, `rrc`, `rrs`, and `rrcs` instructions. Supply a v2 custom
collective with `--spec request.json` for out-of-place custom schedules. The
reader limits UTF-8 documents to 2 MiB and rejects XML directives,
unsupported instructions, and programs that exceed its graph or provenance
limits.

Some legacy out-of-place ReduceScatter programs accumulate partial sums in
the input buffer before copying the result into a separate output. To inspect
or replay one, pass `--allow-input-writes` or call
`read_msccl_xml(xml, allow_input_writes=True)`. The checker requires a
single-chunk accumulation to preserve the original input slot's prior
contributors and the ReduceScatter column. Local threadblock order or a
publishing wait must order conflicting input accesses. `check-xml` reports
`mutates_inputs` for these programs. The native program can overwrite
its caller's input buffer. CPU replay updates private storage and returns the
collective outputs and their original input slots. [Pinned interpreter buffer offsets](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/collectives/device/msccl_interpreter.h#L142-L197)

The checker pairs each directed peer FIFO by channel and transfer count
and tracks progress with the protocol's credit window. It follows
threadblock dependencies, checks initialized and ordered buffer accesses,
and verifies the original input slots contributing to each output. The CPU
instruction interpreter executes one iteration with one finite scalar per
input chunk and returns the value and contributing slots per rank and offset.
The Python entry points are `read_msccl_xml`, `validate_runtime_program`,
and `simulate_runtime_program`. [Pinned runtime interpreter](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/collectives/device/msccl_interpreter.h)

### Compare source and runtime execution

```sh
msccl export schedule.json --format msccl-xml -o schedule.xml
msccl replay schedule.json --inputs inputs.json --xml schedule.xml
printf '%s\n' '[[2], [3], [5]]' | \
  msccl replay gather.json --inputs - --padded gather-runtime.json
```

`replay` runs the Plan's CPU reference interpreter and reports its numeric values, original input offsets, and round statistics. With `--xml` or `--padded`, it also replays the runtime instructions and requires every output scalar and its exact contributors to match the Plan. A mismatch identifies the first differing rank and scalar offset. Use `--elements-per-chunk` for aligned multi-element vectors and `--element-bytes` to set runtime message sizing.

Both executions use finite Python arithmetic in their own operand order. The comparison detects a difference in floating-point grouping even when the two results have the same contributors. In Python, use `replay_plan(plan, inputs)` for the reference report and `verify_runtime_replay(plan, runtime, inputs)` for the comparison. Pass `layout` for a padded runtime bundle.

### Set an explicit numeric width

```sh
msccl replay schedule.json --inputs inputs.json --xml schedule.xml --dtype float16
```

`--dtype` applies to both the CPU reference and instruction replay. Floating-point inputs and each addition round to the chosen format, with ties to even. Floating-point results that exceed the format's finite range raise an error. Integer input values must fit the selected signed or unsigned width, and arithmetic wraps at that width. The runtime message layout uses the datatype's byte width. An explicit `--element-bytes` must agree with it. The Python replay functions accept the same `dtype` keyword using the `DType` enum from authored schedules.

### Read per-rank binary buffers

```sh
msccl replay schedule.json --binary-inputs input-buffers/buffers.json --xml schedule.xml
```

The `msccl.rank-buffers/v2` manifest declares `dtype`, `byte_order` (`little` or `big`), and `elements_per_chunk`. Its `ranks` array follows communicator rank order. Each entry gives a relative `.bin` asset, the scalar count in `elements`, and the file's `sha256` digest. A zero-element rank uses an empty file. Replay checks the byte count, digest, and whole-chunk alignment before interpreting the data. It infers the datatype and chunk width from the manifest. Python exposes `RankBuffers`, `load_rank_buffers`, and `write_rank_buffers` for exchanging these files.

Add `--binary-output result-buffers` to publish typed output files in a new directory. The JSON report still gives the values and original input offsets. The generated manifest records the same datatype and chunk width. The output uses the input's byte order when available and defaults to little endian for JSON input. Set `--output-byte-order` to choose explicitly.

### Select a verified runtime program

```sh
msccl select-runtime examples/runtime-catalog/catalog.json allreduce \
  --ranks 2 --count 9 --element-bytes 4
```

The catalog binds local XML assets by SHA-256. A call matches a program when
the collective, rank count, buffer layout, half-open byte window, and loop
chunk alignment agree. The eligible entry with the highest priority wins.
The command prints its asset and checksum, along with the reason for each
rejected or lower-priority entry. The example selects `basic` at 36 bytes
because nine elements cannot divide into `wide`'s two loop chunks.

Use `--protocol` to require a protocol and `--topology` to check the program's
required directed links. Low-latency entries also check the pinned
grid iteration limit. For a custom
program, also provide the request with `--spec`. In Python,
`load_runtime_catalog(path).select(CatalogQuery(...))` returns a verified
entry, and `.inspect(query)` provides diagnostics for every entry.
For legacy input accumulators, opt in at the catalog entry with
`"allow_input_writes": true` and at selection or message replay with
`--allow-input-writes` (Python `CatalogQuery(allow_input_writes=True, ...)`).

An entry can declare `"dtypes": ["float16", "bfloat16"]` to limit the
program to those datatypes. Pass `--dtype` to `select-runtime` or
`replay-message` to choose by datatype and infer the byte width. The
datatype also sets the CPU replay arithmetic. A call described only by
`--element-bytes` can use entries without datatype qualifiers.
Entries with equal priority can share a byte window when they share no
eligible datatype or aligned message size. In Python, use
`CatalogQuery(..., dtype="float16")` with its two-byte element width.

### Replay a full aligned message

Supply one flat scalar input buffer per rank. The per-call element count
and byte width select the program and determine how many adjacent scalars
each XML chunk contains. The result includes scalar values and their input
rank and offset origins. It also reports how many grid iterations the
low-latency protocol uses. Select a catalog entry automatically or supply one
program directly with `--xml`.

```sh
printf '%s\n' '[[1,2,3,4,5,6,7,8],[8,7,6,5,4,3,2,1]]' | \
  msccl replay-message allreduce --catalog examples/runtime-catalog/catalog.json \
    --ranks 2 --count 8 --element-bytes 4 --inputs -
```

Both ranks receive eight values of 9. The catalog selects `wide`, and each
of its two chunks holds four scalars. Use `--inplace` for an XML program
with in-place layout. The replay models aliasing internally and returns
fresh buffers. Reduction uses finite host numerics in program order. In
Python, call `simulate_runtime_message(program_or_catalog, query, inputs)`.

## Migration

`simulate-xml`, `simulate-message`, and `simulate-padded` remain available as
aliases for `replay-xml`, `replay-message`, and `replay-padded`. `simulate`
continues to return the Plan's values as arrays. `replay` adds original input
offsets and statistics, and can also compare XML execution with the Plan.

The pre-v2 Git archive preserves the MSCCLang DSL, legacy solver interface, registered machine plans, and NCCL launcher. The v2 command accepts named dataflow programs and produces portable schedules for planning, inspection, and CPU replay. CSV and DOT are inspection formats, and `msccl-xml` lowers supported schedules for the legacy runtime. Hardware launching and registration belong to the runtime integration.

The original MSCCL Tools project was created by [Microsoft and its contributors](https://github.com/microsoft/msccl-tools). This repository remains distributed under the [MIT license](LICENSE).
