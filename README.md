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

## Expand plans across message instances

```sh
msccl topology complete --ranks 2 -o topology.json
msccl plan alltoall --topology topology.json --chunks 2 -o transfer.json
msccl expand transfer.json --instances 3 --layout interleaved -o transfer-expanded.json
msccl check transfer-expanded.json
```

Each instance repeats the input-to-output dependencies. The default blocked layout keeps the chunks of one instance adjacent within each peer segment. Interleaved layout places all instances of a chunk next to each other. For a custom collective, each rank's input and output extents set its segment widths.

Expansion assigns new buffers and schedules transfers against the original link and shared capacity limits. It checks the input plan, buffer extents, output sources, and the resulting schedule. The default work budget is one million items and can be set with `--max-work-items`. The Python entry point is `expand_plan_instances(plan, instances, layout="blocked")`.

## Repeat a collective at a steady launch interval

```sh
msccl plan broadcast --root 0 --chunks 1 \
  --topology examples/pipeline-shared-ends-topology.json -o broadcast.json
msccl plan-pipeline broadcast.json --max-interval 3 --max-latency 4 -o periodic.json
msccl check-pipeline periodic.json --reprove-timeout-ms 2500
msccl expand-pipeline periodic.json --instances 3 -o batched.json
msccl export-padded batched.json -o batched-runtime.json
```

The periodic planner repeats the same collective route for each message. Each launch follows the witness's operation offsets. If two offsets have the same remainder when divided by the launch interval, those operations share one physical phase in steady state. The solver checks directed links, shared groups, the optional local reduction budget, and every operation dependency. It minimizes the launch interval and then the per-instance latency, subject to both supplied bounds. `--preserve-rounds` retains barriers between source rounds. A fresh proof from `check-pipeline` uses the saved pattern's actual latency as its cap.

The example's first and final hops share one resource. A three-round latency budget requires a three-round launch interval. Allowing a fourth latency round moves the final hop to the other phase and reduces the launch interval to two. Three launches finish in eight rounds, with each rank's message buffers concatenated in launch order. `expand-pipeline --format witness` writes all per-job operations and placements for `check-workload`. Use `compile_pipeline`, `validate_pipeline`, and `materialize_pipeline` from Python. These round counts describe the capacity model. Actual throughput depends on runtime execution.

### Choose routes for repeated launches

```sh
msccl solve-pipeline --collective broadcast --root 0 \
  --topology examples/pipeline-alternate-relay-topology.json \
  --max-interval 2 --max-latency 2 -o routed-periodic.json
msccl check-pipeline routed-periodic.json --reprove-timeout-ms 2500
msccl expand-pipeline routed-periodic.json --instances 3 -o routed-batch.json
```

`solve-pipeline` starts with a collective request and picks both the transfer routes and their repeated phases. In the diamond example, the cheaper path to rank 3 shares a resource with a required transfer to rank 1. Keeping that path needs two launch rounds. Joint synthesis picks the other path and proves an interval of one round at the same two-round latency. Three launches finish in four rounds. The witness records joint routing so a fresh proof searches the same route space. Use `synthesize_pipeline(topology, request, ...)` from Python.

## Compose collective stages

```sh
msccl topology complete --ranks 2 -o topology.json
msccl plan reduce-scatter --chunks 2 --topology topology.json -o scatter.json
msccl plan allgather --chunks 2 --topology topology.json -o gather.json
msccl compose scatter.json gather.json -o allreduce.json
msccl check allreduce.json
```

The composer connects each stage's rank outputs to the next stage's rank inputs. Stages must have the same topology and matching handoff sizes. The reduced chunks can move on to the gather as soon as their dependencies and link capacity allow. A reduce-scatter followed by a matching allgather becomes an allreduce. Other combinations derive a custom contract from the verified original inputs, or you can supply an explicit custom contract with `--spec`. Use `compose_plans(stages)` from Python.

## Schedule independent collectives together

```sh
msccl plan-workload examples/workload-gradient-exchange.json --max-rounds 2 -o workload.json
msccl check-workload workload.json --reprove-timeout-ms 2500
msccl check-workload workload.json --format schedule -o workload-schedule.json
printf '%s\n' '[[2, 3, 10], [5, 7, 20]]' | msccl simulate workload-schedule.json --inputs -
```

A workload lists independent collectives on one topology. Each job supplies a built-in or custom collective `request`, or an existing `plan` with fixed routes. The planner assigns job operations to rounds under the shared directed link and capacity group limits. It proves the shortest combined schedule within `--max-rounds` for the selected job routes. Jobs can set a zero-based `release` and an exclusive `deadline`. `preserve_rounds` keeps barriers between the source plan's nonempty rounds. `--max-reductions-per-rank` adds a local operation budget for each rank in each round.

The gradient example overlaps AllGather traffic with the local sums from ReduceScatter and completes both jobs in two rounds. Each rank's input and output buffers concatenate the jobs in manifest order. The example returns `[[7, 10, 20], [10, 10, 20]]`. The witness records every operation's assigned round. The verifier reconstructs the combined provenance and checks job windows, barriers, and capacities. `--reprove-timeout-ms` establishes the minimum again under a fresh time budget. The exported schedule uses the standard `check`, `export`, and padding commands.

`examples/workload-shared-port.json` broadcasts from both ends of a directed line. Its shared middle port requires three rounds. In Python, use `WorkloadJob`, `compile_workload`, and `validate_workload`. Use `place_workload` to verify user-supplied round assignments.

### Synthesize routes together

```sh
msccl plan-workload examples/workload-alternate-relays.json --routing joint \
  --max-rounds 2 -o routed.json
msccl check-workload routed.json --reprove-timeout-ms 2500
msccl check-workload routed.json --format schedule -o routed-schedule.json
msccl export-padded routed-schedule.json -o runtime-bundle.json
```

`--routing joint` searches the shared topology for both routes and operation rounds for each collective request. Each transfer or sum reads values present at the start of its round. Releases, deadlines, directed capacities, shared capacity groups, and the optional local reduction budget still apply.

In the directed diamond example, each independently routed broadcast prefers the same lower-cost relay. The two fixed routes need three rounds. Joint synthesis uses both relays and finishes in two rounds. The witness records joint routing so `check-workload --reprove-timeout-ms` can search over routes again. A model, work, or timeout limit ends the search with an unproved minimum. In Python, use `WorkloadRequest`, `compile_joint_workload`, and `read_joint_workload`.

### Reserve an existing schedule

```sh
msccl plan-workload examples/workload-reserved-egress.json --routing joint \
  --max-rounds 2 -o reserved.json
msccl check-workload reserved.json --reprove-timeout-ms 2500
```

Add a job with a `plan` and `placements` to keep an existing schedule in the workload. Placements are zero-based absolute rounds in the source Plan's round and operation order. The reserved transfers and sums consume the same capacity as the newly synthesized jobs. The example preserves a checkpoint transfer on the first relay and routes a broadcast through the second relay to meet its deadline. The witness saves the reserved job names, Plans, and placements for a fresh proof. Use `WorkloadReservation(job, placements)` from Python.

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

## Export an MSCCL runtime program

```sh
msccl topology line --ranks 3 -o topology.json
msccl plan allreduce --topology topology.json --chunks 2 -o schedule.json
msccl export schedule.json --format msccl-xml --channels 2 --max-bytes 16777216 -o schedule.xml
```

The legacy MSCCL/NCCL XML exporter defaults to `Simple` and uses separate input and output buffers. It supports `allgather`, `alltoall`, `allreduce`, and `reduce-scatter`. Custom programs can use the legacy custom-collective entry point when every nonempty input and output buffer uses the same chunk count. Use a matching communicator and `ncclSum` for plans with sum reductions. The exporter rejects broadcast plans because broadcast requires root-aware runtime registration. [Pinned runtime selector](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/graph/tuning.cc)

The exporter verifies the plan before assigning input, output, and scratch offsets. It pairs each transfer on a directed peer channel, combines contiguous transfers into bounded runs, and emits waits for values published by other threadblocks. Sender and receiver steps use the same chunk count. Local sums accumulate with copy and reduction steps. Copies initialize any outputs that use local input slots or repeat a logical result. The Python entry point is `export_msccl_xml(plan, channels=1, max_bytes=134217728)`.

The caller's message must divide evenly into the declared loop chunks. The exclusive `--max-bytes` limit determines how much scratch the legacy runtime reserves and defaults to 128 MiB for `Simple`. The exporter checks the pinned runtime's offset, peer, threadblock, and step limits. CPU replay verifies FIFO pairing, cross-block dependencies, and buffer results. The XML retains data dependencies and per-peer order. Device execution can overlap independent ranks, so physical timing and hardware bandwidth require a GPU run. [Pinned runtime XML parser](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/graph/topo.cc)

### Export a low-latency XML program

```sh
msccl export schedule.json --format msccl-xml --protocol LL128 --max-bytes 16777216 -o schedule-ll128.xml
msccl check-xml schedule-ll128.xml
```

`LL` and `LL128` support multi-rank XML and default to unit instructions.
The checker uses eight step credits per directed peer FIFO for these
protocols. The pinned default buffers carry up to 32,768 bytes per chunk
in an `LL` grid iteration and 576,000 bytes in an `LL128` grid iteration.
Longer aligned chunks keep their full buffer stride across successive grid
offsets, including the shorter final slice. The default export window
covers one grid. Set `--max-bytes` to allow larger messages. Export and
whole-message replay enforce the 65,536-iteration space in the pinned
dependency flags. Imported XML byte windows still apply. Use
`protocol=RuntimeProtocol.LL128` and `max_bytes=16777216` in Python.
Compact export uses `Simple`. CPU replay checks buffer order, numeric values,
and contributors. Device timing and selecting protocols on a GPU depend on
the communicator and runtime settings. [Pinned buffers](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/init.cc#L451-L468) · [Protocol primitives](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/collectives/device/primitives.h#L45-L74) · [Device loop](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/collectives/device/msccl_interpreter.h#L78-L153) · [Dependency flags](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/collectives/device/msccl_interpreter.h#L12-L19)

Add `--inplace` for an `LL` or `LL128` AllReduce export that uses the same
input and output buffer on each rank. The exporter stages intermediate values
in scratch and waits for each rank's input readers before overwriting its
buffer. Verification requires local threadblock order or publishing waits for
aliased reads and writes. Use `--inplace` when selecting or replaying this
program. Python export takes `inplace=True`. [Pinned in-place selector](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/graph/tuning.cc#L309-L371) · [AllReduce dispatch](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/collectives/device/all_reduce.h#L426-L451)

Add `--batch` or pass `batch=True` to combine contiguous sends, receives,
and local copies into XML instructions with `cnt` up to 71. The native
interpreter splits each instruction according to the payload bytes it can
carry per step and the full logical chunk size. A logical chunk wider than
one grid uses one chunk per primitive, including at its tail. The verifier
checks send and receive subgroup sizes and FIFO progress across every
admitted size class in the XML window. Batched programs use local ordering
for buffer reads and writes. Reduction and fused instructions retain
unit counts. [Runtime subgroup limit](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/enqueue.cc#L669-L712) · [Proxy steps](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/proxy.cc#L403-L435)

### Fuse a one-channel program

```sh
msccl compile examples/ring-program.json --topology examples/ring-shared-topology.json \
  --format msccl-xml --compact -o ring-compact.xml
```

Use `--compact` on either XML command or pass `compact=True` to `export_msccl_xml`. The exporter can fuse a receive with a binary sum against a local input, a forward, or both. Fusion uses a single send and receive peer per rank and writes materialized results directly to their output offsets. The compiler checks message identities and progress with the pinned Simple interpreter's two-chunk peer window. It uses regular lowering for incompatible schedules, multiple channels, and candidates that exceed interpreter limits. [Pinned Simple interpreter](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/collectives/device/msccl_interpreter.h) · [Pinned transport constants](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/include/msccl.h)

On the authored three-rank ring, compact XML uses one threadblock and zero scratch chunks per rank. The plan still models six rounds, and every rank's input buffer remains separate from its result. The offline replay checks the same result and exact contribution counts across overlapping interpreter iterations.

### Reuse scratch slots

Add `--reuse-scratch` to `msccl export` or `msccl compile --format msccl-xml`.
The exporter derives scratch lifetimes from the actual threadblock order and
the dependencies in the emitted instructions. It keeps contiguous instruction
batches intact and replays the optimized XML to check its provenance before
returning it. Use `--max-scratch-slots` to cap the declared allocation on each
rank. A program that cannot satisfy the bound produces an error before export.

```sh
msccl export schedule.json --format msccl-xml --channels 2 \
  --reuse-scratch --max-scratch-slots 32 -o reuse.xml
msccl check-xml reuse.xml
```

Use `export_msccl_xml(plan, reuse_scratch=True, max_scratch_slots=32)` in Python.

Use `--exact-scratch` to prove the minimum scratch extent on each rank for the
lowered instruction order. It can split the space from a retired batch among
multiple live ranges while keeping each source and destination contiguous.
The proof uses the existing local threadblock dependencies, including waits,
and the same instruction counts. The optional `msccl-planner[exact]` extra is
needed for bounds that require search. `--scratch-timeout-ms` sets one time
budget across ranks. If an allocation cannot be proved within that budget,
export reports the timeout and leaves the destination file untouched.

```sh
msccl topology line --ranks 4 --capacity 2 -o topology.json
msccl plan reduce-scatter --topology topology.json --chunks 3 -o reduce-scatter.json
msccl export reduce-scatter.json --format msccl-xml --channels 2 \
  --exact-scratch --scratch-timeout-ms 2000 --max-scratch-slots 18 -o bounded.xml
msccl check-xml bounded.xml
```

For this four-rank ReduceScatter, greedy reuse needs 19 scratch slots on
rank 1, and the exact layout proves that 18 suffice. In Python, pass
`exact_scratch=True` and optionally `scratch_timeout_ms=2000` to
`export_msccl_xml`. If there is an error, `ScratchAllocationError.reason`
distinguishes an `infeasible` cap from `timeout`, `model-limit`,
`solver-unknown`, and a missing optional `dependency`.

Run `python examples/fit_hierarchical_scratch_budget.py` to fit a two-host
AllReduce into eight scratch slots per rank and check every output's value
and contributors by CPU replay. The greedy layout peaks at nine slots.

### Export an asymmetric collective with explicit padding

```sh
msccl topology line --ranks 3 -o topology.json
msccl plan gather --root 1 --topology topology.json -o gather.json
msccl export-padded gather.json -o gather-runtime.json
printf '%s\n' '[[2], [3], [5]]' | msccl replay-padded gather-runtime.json --inputs -
```

The bundle stores the logical layout and its runtime program together. The host
places each logical input in the prefix of a uniform per-rank buffer and fills
the padding with zeros. Logical outputs keep their original indices and discard
the physical padding. The exported schedule keeps the same directed transfers
and rounds. The bundle for a single rank uses a host plan. Set
`--elements-per-chunk` to replay several scalars per logical chunk. In Python,
`pad_custom_plan`, `pack_padded_inputs`, and `unpack_padded_outputs` expose the
layout transformation and host-buffer contract.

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
