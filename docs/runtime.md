# Runtime XML export

Choose a legacy protocol, bound scratch allocation, and preserve logical layouts in the exported artifact. Run these commands from the repository root.

## Export an MSCCL runtime program

```sh
msccl topology line --ranks 3 -o topology.json
msccl plan allreduce --topology topology.json --chunks 2 -o schedule.json
msccl export schedule.json --format msccl-xml --channels 2 --max-bytes 16777216 -o schedule.xml
```

The legacy MSCCL/NCCL XML exporter defaults to `Simple` and uses separate input and output buffers. It supports `allgather`, `alltoall`, `allreduce`, and `reduce-scatter`. Custom programs can use the legacy custom-collective entry point when every nonempty input and output buffer uses the same chunk count. Use a matching communicator and `ncclSum` for plans with sum reductions. The exporter rejects broadcast plans because broadcast requires root-aware runtime registration. [Pinned runtime selector](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/graph/tuning.cc)

The exporter verifies the plan before assigning input, output, and scratch offsets. It pairs each transfer on a directed peer channel, combines contiguous transfers into bounded runs, and emits waits for values published by other threadblocks. Sender and receiver steps use the same chunk count. Local sums accumulate with copy and reduction steps. Copies initialize any outputs that use local input slots or repeat a logical result. The Python entry point is `export_msccl_xml(plan, channels=1, max_bytes=134217728)`.

The caller's message must divide evenly into the declared loop chunks. The exclusive `--max-bytes` limit defaults to 128 MiB for `Simple`. At registration, the pinned runtime computes `maxBytes * s_chunks / nchunksperloop` with integer division for each program and reserves the maximum across valid programs on the local rank. The enqueue path checks the same formula using the actual call size. [Scratch reservation](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/init.cc#L805-L835) · [Enqueue check](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/enqueue.cc#L578-L591)

The exporter checks offset, peer, threadblock, and step limits. CPU replay verifies FIFO pairing, cross-block dependencies, and buffer results. The XML retains data dependencies and per-peer order. Device execution can overlap independent ranks, so physical timing and hardware bandwidth require a GPU run. [Pinned runtime XML parser](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/graph/topo.cc)

The reader accepts empty local threadblocks emitted by the legacy exporter.
These blocks retain their native IDs and count toward the per-rank limit.
They contribute zero instructions and cannot publish a dependency or
declare a send or receive peer.

The exporter gives an idle rank one peerless, empty local threadblock. Its
native grid retains one block for the group-launch barrier, with zero
instructions during CPU replay. [Pinned launch barrier](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/enqueue.cc)

Use `lower-broadcast` when a caller can select a fixed-root program through
`ncclCustomCollective`. Lowering preserves the original transfers, output
slots, and root provenance. The result is a portable custom plan that uses
the ordinary XML export and replay commands.
[Pinned custom-call declaration](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/nccl.h.in)

```sh
msccl topology line --ranks 3 -o broadcast-topology.json
msccl plan broadcast --topology broadcast-topology.json --root 2 --chunks 2 -o broadcast-plan.json
msccl lower-broadcast broadcast-plan.json -o custom-broadcast.json
msccl export custom-broadcast.json --format msccl-xml -o custom-broadcast.xml
msccl check-custom-launch custom-broadcast.json --xml custom-broadcast.xml --count 2 --dtype int32
printf '%s\n' '[[], [], [17, 23]]' | msccl replay custom-broadcast.json --xml custom-broadcast.xml --inputs -
```

The host replay supplies data only at the declared root. For a pinned
native launch, register one root-specific XML in `MSCCL_XML_FILES` before
creating the communicator, with `MSCCL_CONFIG` unset. Confirm that the
program registered, then call `ncclCustomCollective` with the full message
element count and algorithm index 0. Pass distinct device input and output
pointers on each rank, including ranks whose XML reads no inputs. In Python,
call `broadcast_as_custom_plan(plan)`.
[Pinned algorithm loading](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/graph/topo.cc) · [Pinned selector](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/graph/tuning.cc) · [Pinned argument checks](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/misc/argcheck.cc)

`check-custom-launch` verifies the custom XML contract against the plan
and reports the device buffer byte lengths, the runtime scratch required
for the call, and the reservation at the XML maximum. The report budgets
one scalar of backing when a logical buffer is empty so both arguments
can point to device storage. It checks message alignment and protocol limits
without initializing a communicator. Run `python examples/check_a_custom_launch.py`
to inspect a three-rank delivery with one relay and verify its input offsets.
Python exposes `inspect_custom_launch`.

For a custom XML with an authorized input accumulator, add
`--allow-input-writes`. The launch report lists `written_input_chunks` per
rank, in zero-based XML chunk order. Multiply each chunk index by
`elements_per_chunk` to locate its start in the corresponding input buffer.
Python uses `allow_input_writes=True` for the same check.

Use `--inplace` for a multi-rank `Simple` AllGather when the local input
already occupies its rank's shard in the receive buffer. The input pointer is
the output base plus `rank * count` elements in the NCCL call. The exporter
can receive other shards directly into their disjoint output ranges and
leave the local shard in place. Use `inplace=True` from Python.
[Pinned buffer selector](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/graph/tuning.cc#L284-L305) · [AllGather dispatch](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/collectives/device/all_gather.h#L92-L108)

```sh
msccl plan allgather --topology topology.json --chunks 2 -o gather.json
msccl export gather.json --format msccl-xml --inplace -o gather-inplace.xml
msccl check-xml gather-inplace.xml
```

For a single-channel ring, add `--compact` to fuse a receive with its
forwarding send into one instruction. The exporter uses this path when
it can pair every transfer and prove bounded FIFO progress.

`Simple` ReduceScatter also accepts `--inplace` on multiple ranks. Here the
receive pointer is the input base plus `rank * count` elements. The exporter
stages each reduced shard and publishes it after that rank's peer blocks have
finished. Scratch reuse remains available. [Pinned buffer selector](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/graph/tuning.cc#L298-L305) · [ReduceScatter dispatch](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/collectives/device/reduce_scatter.h#L83-L99)

With one channel and `--compact`, direct peer contributions can accumulate
in that shard without scratch. The compact path requires each reduction to
start with the original local input and preserves its operand order. Other
schedules use the staged path.

```sh
msccl plan reduce-scatter --topology topology.json --chunks 2 -o scatter.json
msccl export scatter.json --format msccl-xml --inplace --reuse-scratch -o scatter-inplace.xml
msccl check-xml scatter-inplace.xml
```

### Check the memory layout for a stock call

Use `check-stock-launch` with the communicator size, call count, and
native datatype. This command checks the XML byte window, loop chunk
alignment, selected protocol, and output contributors before reporting
per-rank storage. Add `--topology` to also check every transfer's directed
link. Custom programs use `check-custom-launch` with an explicit contract.

```sh
msccl check-stock-launch allgather --xml gather-inplace.xml --ranks 3 \
  --count 4 --dtype int32 --inplace
msccl check-stock-launch allreduce --catalog examples/runtime-catalog/catalog.json \
  --ranks 2 --count 8 --dtype int32
```

The `allocation_bytes` array contains the separate input and output lengths
for an out-of-place call, or one shared length for an in-place call. Add
`send_offset_bytes` and `receive_offset_bytes` to the respective bases.
In-place AllGather reads the local shard at its rank offset. In-place
ReduceScatter writes its local result to the corresponding input shard,
and in-place AllReduce uses the same base for both pointers. AllToAll uses
separate buffers. The report identifies the count and unit used for
selection. AllReduce and ReduceScatter use a signed element count.
AllGather uses a signed byte count after the native argument conversion.
AllToAll's direct dispatcher uses an unsigned element count, and the
special `2D` name invokes its own runtime path. [Pinned call classifier](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/graph/tuning.cc#L280-L356) · [Datatype conversion](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/misc/argcheck.cc#L36-L52) · [AllToAll dispatcher](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/collectives/all_to_all.cc#L45-L106)

`scratch_bytes` is the required allocation at the call size.
`registered_scratch_bytes` is the native reservation at the XML maximum.
With `--catalog`, the report also identifies the selected entry and its
communicator's shared reservation in `catalog_registered_scratch_bytes`.
For LL and LL128, the report also includes the grid iteration count and the
maximum chunks per primitive under the default protocol payload size.
For an explicitly authorized out-of-place ReduceScatter that updates inputs,
`written_input_chunks` shows which local slots require writable backing.
The report uses host inspection. The runtime still selects an algorithm
using its actual communicator and availability. [Pinned scratch check](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/enqueue.cc#L578-L591) · [Pinned device loop](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/collectives/device/msccl_interpreter.h#L78-L153)

Call `inspect_stock_launch(program, query)` from Python. Run
`python examples/check_an_inplace_launch.py` to prepare the three alias
offsets and check the full message, including the final one-scalar slice.

### Move an existing XML program to new ranks

Use `relabel-xml` when a validated program should keep its native
instructions after a communicator rank change. List the destination rank
for every source rank in order.

```sh
msccl relabel-xml schedule.xml --mapping 2 0 1 -o relocated.xml
msccl check-xml relocated.xml
```

When both device maps are available, `--fabric` derives the rank mapping
from their physical device identities. The two bundles must describe
equivalent directed links, costs, and shared limits. Every peer connection
declared in the source XML must exist in the source fabric. Pair explicitly
replaced devices with `--replace-device OLD_HOST OLD_DEVICE NEW_HOST NEW_DEVICE`.

```sh
msccl relabel-xml schedule.xml --fabric source-fabric.json target-fabric.json -o relocated.xml
```

The command moves peers and affected offsets while keeping channels, block
IDs, step counts, and wait dependencies. AllToAll input offsets follow
destination ranks, AllGather output offsets follow source ranks, and
ReduceScatter input offsets follow the rank owning each result shard.
A batched access can move as one step when all of its old peer segments
remain adjacent in the same order. An incompatible mapping aborts with
the rank, block, step, and affected buffer operand.

Use `--split-crossings` to relocate a program whose peer segments become
noncontiguous. It keeps unaffected batches and splits both ends of an affected
FIFO at matching chunk boundaries. `--split-batches` expands every batch
into unit instructions. Both modes retarget waits to the terminal instruction
of each original publishing step and check the resulting FIFO order, step
limits, and output sources. Use `runtime-traffic` to inspect the new LL or
LL128 work. In Python, use `split_crossings=True` or `split_batches=True`.
`split_instructions` gives the count of original operations expanded.

Run `python examples/rerank_a_grouped_exchange.py` to move a saved LL128
AllToAll across an interleaved two-host rank map. Selective relocation
splits two operations and uses 19 proxy steps. Splitting all batches
expands four operations and uses 20. Both replay all 32 original result
positions with 160 bytes of communication payload.

For custom layouts supply `--spec`. Use `--format bundle` to store XML,
the remapped contract in `spec`, and both rank maps together. If the
program uses a checked input accumulator, include `--allow-input-writes`
when moving it and when replaying or inspecting the resulting custom call.

The Python APIs are `relabel_msccl_xml` and `migrate_fabric_xml`. Their
result provides `pack_inputs` to remap flat source buffers with a given
scalar width per XML chunk and `restore_replay` to recover values and
contributor offsets in the original order. Run
`python examples/relocate_native_reduce_scatter.py` to move a two-channel,
in-place LL128 program between two host orders and check all 30 output
scalars and 150 contributors with an independent sum. Native execution
and device timing require verification on the destination communicator.

### Relocate a full runtime catalog

Use `relocate-catalog` to move every verified XML entry to the new rank order
of an equivalent fabric. The command checks the source digests and each
entry's directed peers, then validates the remapped programs and their
eligible message sizes. Each destination entry carries its priority,
datatype list, byte window, input-write permission, and remapped custom
contract. The command writes a new directory and publishes `catalog.json`
after its XML assets. Publication requires a single communicator size
matching the two fabric bundles.

```sh
python examples/relocate_a_runtime_catalog.py --directory catalog-example
msccl relocate-catalog catalog-example/before/catalog.json catalog-example/source-fabric.json \
  catalog-example/target-fabric.json new-deployment --split-crossings
msccl select-runtime new-deployment/catalog.json alltoall --ranks 4 --count 2 --dtype int32
msccl select-runtime new-deployment/catalog.json alltoall --ranks 4 --count 2 --dtype float32
```

The example selects the LL128 program for a 32-byte `int32` call and the
Simple program for the same number of bytes with `float32` inputs. The
report includes both rank maps, each asset digest, and the number of
original instructions split to preserve peer order.

In Python, pass the manifest and the two fabric objects to
`migrate_fabric_catalog` and call `result.write(directory)` to publish it.
Use `result.remap_query(source_query)` to convert the custom request and
any supplied peer filter to the destination order before selection.
`result.programs[entry_id]` packs source inputs and restores the checked
values and contributor positions from a CPU replay. Use the actual
destination communicator to verify native registration and launch.

### Publish native stock registrations

`export-native-config` publishes the pinned runtime's `MSCCL_CONFIG` XML
and its verified instruction files. It puts higher-priority catalog
entries first and retains the aligned calls inside each half-open byte
window. The path stored for each asset is absolute. Use the same directory
path on every participating host and set `MSCCL_CONFIG` before creating
the communicator. [Native loader](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/graph/topo.cc#L1219-L1284)

```sh
msccl compact-catalog examples/runtime-catalog/catalog.json compact-stock \
  --max-scratch-bytes 64 --rank-limit 1 31
msccl export-native-config compact-stock/catalog.json native-deployment
msccl verify-native-config compact-stock/catalog.json native-deployment/msccl-config.xml
unset MSCCL_XML_FILES
export MSCCL_CONFIG="$PWD/native-deployment/msccl-config.xml"
```

The runtime allows four registrations for each communicator size. The
topology selector uses collective, buffer mode, protocol availability,
message bytes, and loop alignment. Direct AllToAll uses its own byte and
element-count checks. The exporter checks that every registration fits
the native scratch arithmetic. It rejects datatype
filters, custom contracts, and writes to separate input buffers. For
AllGather, the selected byte window must preserve each scalar width's
alignment after the runtime converts the count to bytes. [Registration limit](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/include/msccl.h#L9) · [Topology selector](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/graph/tuning.cc#L344-L381) · [Direct AllToAll](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/collectives/all_to_all.cc#L45-L89) · [AllGather byte counts](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/misc/argcheck.cc#L46-L53)

Call `write_native_config(manifest, directory)` from Python to publish the
configuration and inspect its registration order and scratch reservations.
`verify_native_config(manifest, config)` checks the published descriptor's
ordered registrations and every asset against the original catalog.
Run `python examples/publish_stock_runtime_config.py` to tighten two
AllReduce windows to 64 and 31 bytes of scratch per rank and replay calls
on both sides of their overlap. Use `--directory` to keep the artifacts.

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
Compact export covers `Simple`, `LL`, and `LL128` with separate buffers,
including single-channel receive-and-forward and receive-and-sum patterns.
Eligible in-place AllGather and AllReduce rings and direct ReduceScatter
also support compact export. The exporter uses ordinary lowering when a
schedule needs an additional peer block or cannot satisfy FIFO ordering.
For separate buffers, it can reorder independent instructions while keeping
the plan's per-peer send and receive order and checking every FIFO credit.
When fused forwarding creates a dependency cycle, the exporter can split
the send from a receive into its final output slot. The separate send waits
for that slot's writer in the same threadblock.
CPU replay checks buffer order, numeric values, and contributors. Device
timing and protocol selection depend on the communicator and runtime settings.
[Pinned buffers](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/init.cc#L451-L468) · [Protocol primitives](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/collectives/device/primitives.h#L45-L74) · [Device loop](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/collectives/device/msccl_interpreter.h#L78-L153) · [Dependency flags](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/collectives/device/msccl_interpreter.h#L12-L19)

Run `python examples/compact_a_low_latency_ring.py` to compare both compact
protocols with ordinary lowering. The three-rank AllGather uses one block
per rank after compaction and replays all 18 scalar results and input
offsets for each protocol.

Run `python examples/compact_an_exact_ring.py` for a four-rank,
capacity-one AllGather. The exact planner uses six rounds and 24 transfers.
The LL128 export keeps one block per rank by separating the forwarding
sends, then checks all 32 output positions and their source offsets.

Add `--inplace` for a `Simple`, `LL`, or `LL128` AllReduce export that uses the same
input and output buffer on each rank. The exporter stages intermediate values
in scratch and waits for each rank's input readers before overwriting its
buffer. Verification requires local threadblock order or publishing waits for
aliased reads and writes. Use `--inplace` when selecting or replaying this
program. Python export takes `inplace=True`. [Pinned in-place selector](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/graph/tuning.cc#L309-L371) · [AllReduce dispatch](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/collectives/device/all_reduce.h#L426-L451)

For a single-channel AllReduce ring, `--compact` uses scratch-free
fused instructions if every use of the original input precedes the write
to its aliased output. Other schedules can still use staged lowering.

The same rank-relative AllGather and ReduceScatter buffers work with `LL`
and `LL128`. The low-latency exporter verifies
ordered aliased access through local threadblocks and publishing waits.
`--batch` remains available for aligned copies and transfers.
`--inplace --compact` uses scratch-free unit instructions for a single-channel
AllGather ring or a ReduceScatter whose peers all contribute directly to the owner.

Add `--batch` or pass `batch=True` to combine contiguous sends, receives,
and local copies into XML instructions with `cnt` up to 71. The native
interpreter splits each instruction according to the payload bytes it can
carry per step and the full logical chunk size. A logical chunk wider than
one grid uses one chunk per primitive, including at its tail. The verifier
checks send and receive subgroup sizes and FIFO progress across every
admitted size class in the XML window. Batched programs use local ordering
for buffer reads and writes. Reduction and fused instructions retain
unit counts. [Runtime subgroup limit](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/enqueue.cc#L669-L712) · [Proxy steps](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/proxy.cc#L403-L435)

### Inspect native peer traffic

Use `runtime-traffic` for an LL or LL128 call to inspect each directed peer
connection. Provide XML directly or select the program through a verified
catalog. The command checks the call's count, datatype, guarded input
writes, and original output contributors.

```sh
msccl topology line --ranks 2 --capacity 3 -o exchange-topology.json
msccl plan alltoall --topology exchange-topology.json --chunks 3 -o exchange.json
msccl export exchange.json --format msccl-xml --protocol LL --batch \
  --max-bytes 200000 -o exchange.xml
msccl runtime-traffic alltoall --xml exchange.xml --ranks 2 --count 24576 --dtype float16
```

The report keeps the XML send and receive counts for every channel and
peer pair. It uses the full chunk byte stride and the pinned default
protocol payload to count primitive calls per grid, the final grid's
payload per chunk, and proxy steps for the complete message. `payload_bytes`
counts communication data, including forwarded chunks. Device protocol
overhead, network framing, and physical timing require hardware measurements.
Use `inspect_runtime_traffic(program, query)` from Python. [Native packet sizing](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/enqueue.cc#L669-L712) · [Native peer proxy work](https://github.com/microsoft/msccl/blob/ed4d30a87e955bdf76116242574908eb85dad32a/src/proxy.cc#L403-L435)

Run `python examples/profile_low_latency_exchange.py` to compare a grouped
and a unit program for the same AllToAll. At the smaller call, grouping
reduces each peer's proxy steps from three to one. The largest call needs
two grids, including a two-byte slice of each chunk at the end. Both
programs retain the same scalar values and original offsets in CPU replay.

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
and the same instruction counts. Equal-width lifetimes use a minimum chain
cover and a matching set of mutually unordered ranges to verify its extent.
The optional `msccl-planner[exact]` solver handles mixed-width cases that
need search. `--scratch-timeout-ms` sets one time budget across ranks. If an
allocation cannot be proved within that budget, export reports the timeout
and leaves the destination file untouched.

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

Use `--max-scratch-bytes` to budget each rank's legacy registration
reservation at the exported message window. In the same example, 18
scratch slots and 12 loop chunks at `--max-bytes 97` reserve 145 bytes on
the busiest rank. A 144-byte cap rejects this window. Set both a slot and a
byte cap to enforce both limits.

```sh
msccl export reduce-scatter.json --format msccl-xml --channels 2 \
  --exact-scratch --max-bytes 97 --max-scratch-bytes 145 -o bounded-bytes.xml
```

`export-fused` supports the same option. Pass `max_scratch_bytes` on either
Python XML exporter. The budget applies to the effective protocol window
that appears in the XML.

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
`replay_padded_message(layout, program, inputs)` packs the message, runs it on
the host, and returns values and contributor offsets in logical order.
`pad_custom_plan`, `pack_padded_inputs`, and `unpack_padded_outputs` expose the
layout transformation and host-buffer contract.
