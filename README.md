# CommScheduler

CommScheduler compiles collective communication schedules for directed network topologies. Inspect which links carry each chunk, verify its input contributors, and replay result values on a CPU. The package requires Python 3.11 or later. Install `.[exact]` to run bounded proofs with the optional Z3 solver.

## Build and check a plan

```sh
python -m pip install .
commscheduler topology ring --ranks 3 --capacity 1 -o topology.json
commscheduler plan allreduce --topology topology.json --chunks 2 -o schedule.json
commscheduler check schedule.json
commscheduler check schedule.json --capacity-report
printf '%s\n' '[[1, 10], [2, 20], [3, 30]]' > inputs.json
commscheduler replay schedule.json --inputs inputs.json
commscheduler export schedule.json --format csv -o trace.csv
commscheduler export schedule.json --format dot -o links.dot
```

The CPU reference report gives `[[6, 60], [6, 60], [6, 60]]` in `values` and lists each output's original input offsets in `origins`. `check` reports round counts, transfers, local reductions, peak link load, and storage slots per rank. Output defaults to standard output. Use `python -m commscheduler` to run directly from a source checkout.

The optional [capacity report](docs/collectives.md#inspect-link-capacity) shows which links and shared resources fill their slots and when they first reach peak load.

Export a supported plan and compare every scalar and original input offset with the CPU reference.

```sh
commscheduler export schedule.json --format commscheduler-xml -o schedule.xml
commscheduler check-xml schedule.xml
commscheduler replay schedule.json --inputs inputs.json --xml schedule.xml
```

Planner rounds describe dependency and capacity constraints. The XML checker follows the emitted threadblock order and directed peer FIFOs. Runtime latency, bandwidth, and clustered execution require measurement on the target hardware.

## Work with schedule artifacts

| Artifact | Create or inspect it |
| --- | --- |
| Directed topology and shared capacities | Build presets with `topology`, or use `import-topology` with an NVIDIA capture. [Topology guide](docs/topology.md) |
| Portable Plan | Use `plan`, `plan-custom`, or `compile` to create a schedule. Use `check` for capacity and provenance. [Collective guide](docs/collectives.md) |
| Fused trace | Use `plan-fused` for a receive-and-reduce trace with its dependency and wire rounds. Use `check-fused` to verify the trace and `export-fused` to lower it. [Multi-host guide](docs/distributed.md) |
| Repeated pattern or workload witness | Use `solve-pipeline` or `plan-workload` to preserve route choices and operation placements for verification. [Workload guide](docs/workloads.md) |
| Runtime XML, padded bundle, or exact-size catalog | Use `export`, `export-padded`, or `export-portfolio-catalog`. [Export guide](docs/runtime.md) · [Replay guide](docs/replay.md) |
| Scratch reservations for a runtime catalog | Use `catalog-memory` to check shared or rank-specific limits before registration. [Memory guide](docs/memory.md) |
| Dispatch windows under memory limits | Use `catalog-capacity` to find tighter XML registration bounds. [Capacity guide](docs/capacity.md) |

## Topology, rank placement, and repair

- <a name="topology-and-operation-formats"></a>[Topology and operation formats](docs/topology.md#topology-and-operation-formats)
- <a name="import-an-nvidia-topology-capture"></a>[Import an NVIDIA topology capture](docs/topology.md#import-an-nvidia-topology-capture)
- <a name="compose-a-fabric-from-saved-gpu-maps"></a>[Compose a fabric from saved GPU maps](docs/topology.md#compose-a-fabric-from-saved-gpu-maps)
- <a name="replicate-a-local-topology-across-hosts"></a>[Replicate a local topology across hosts](docs/topology.md#replicate-a-local-topology-across-hosts)
- <a name="bind-a-performance-profile-to-devices"></a>[Bind a performance profile to devices](docs/topology.md#bind-a-performance-profile-to-devices)
- <a name="move-a-verified-plan-to-equivalent-ranks"></a>[Move a verified plan to equivalent ranks](docs/topology.md#move-a-verified-plan-to-equivalent-ranks)
- <a name="repair-a-schedule-after-a-topology-change"></a>[Repair a schedule after a topology change](docs/topology.md#repair-a-schedule-after-a-topology-change)
- <a name="choose-one-schedule-for-both-fabrics"></a>[Choose one schedule for both fabrics](docs/fabric-variants.md#choose-one-schedule-for-both-fabrics)
- <a name="check-the-original-capacity-limits"></a>[Check the original capacity limits](docs/fabric-variants.md#check-the-original-capacity-limits)
- <a name="prove-the-common-round-bound"></a>[Prove the common round bound](docs/fabric-variants.md#prove-the-common-round-bound)
- <a name="compare-modeled-duration-across-fabrics"></a>[Compare modeled duration across fabrics](docs/fabric-variants.md#compare-modeled-duration-across-fabrics)

## Routing, proofs, and message sizes

- <a name="compare-routing-strategies"></a>[Compare routing strategies](docs/synthesis.md#compare-routing-strategies)
- <a name="prove-the-minimum-round-count"></a>[Prove the minimum round count](docs/synthesis.md#prove-the-minimum-round-count)
- <a name="inspect-certified-topology-bounds"></a>[Inspect certified topology bounds](docs/synthesis.md#inspect-certified-topology-bounds)
- <a name="prove-round-and-transfer-tradeoffs"></a>[Prove round and transfer tradeoffs](docs/synthesis.md#prove-round-and-transfer-tradeoffs)
- <a name="estimate-a-schedule-at-the-calls-message-size"></a>[Estimate a schedule at the call's message size](docs/synthesis.md#estimate-a-schedule-at-the-calls-message-size)
- <a name="synthesize-for-a-call-size"></a>[Synthesize for a call size](docs/synthesis.md#synthesize-for-a-call-size)
- <a name="synthesize-a-message-size-portfolio"></a>[Synthesize a message-size portfolio](docs/synthesis.md#synthesize-a-message-size-portfolio)

## Collective layouts and authored schedules

- <a name="inspect-link-capacity"></a>[Inspect link capacity](docs/collectives.md#inspect-link-capacity)
- <a name="compare-two-schedules"></a>[Compare two schedules](docs/collectives.md#compare-two-schedules)
- <a name="collectives-and-chunk-order"></a>[Collectives and chunk order](docs/collectives.md#collectives-and-chunk-order)
- <a name="rooted-prefix-and-multiroot-collectives"></a>[Rooted, prefix, and multiroot collectives](docs/collectives.md#rooted-prefix-and-multiroot-collectives)
- <a name="define-a-custom-collective"></a>[Define a custom collective](docs/collectives.md#define-a-custom-collective)
- <a name="author-a-schedule"></a>[Author a schedule](docs/collectives.md#author-a-schedule)
- <a name="check-fabric-capacity-and-output-layout"></a>[Check fabric capacity and output layout](docs/collectives.md#check-fabric-capacity-and-output-layout)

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

## Runtime XML export

- <a name="export-an-commscheduler-runtime-program"></a>[Export an CommScheduler runtime program](docs/runtime.md#export-an-commscheduler-runtime-program)
- <a name="check-the-memory-layout-for-a-stock-call"></a>[Check the memory layout for a stock call](docs/runtime.md#check-the-memory-layout-for-a-stock-call)
- <a name="move-an-existing-xml-program-to-new-ranks"></a>[Move an existing XML program to new ranks](docs/runtime.md#move-an-existing-xml-program-to-new-ranks)
- <a name="relocate-a-full-runtime-catalog"></a>[Relocate a full runtime catalog](docs/runtime.md#relocate-a-full-runtime-catalog)
- <a name="publish-native-stock-registrations"></a>[Publish native stock registrations](docs/runtime.md#publish-native-stock-registrations)
- <a name="export-a-low-latency-xml-program"></a>[Export a low-latency XML program](docs/runtime.md#export-a-low-latency-xml-program)
- <a name="inspect-native-peer-traffic"></a>[Inspect native peer traffic](docs/runtime.md#inspect-native-peer-traffic)
- <a name="fuse-a-one-channel-program"></a>[Fuse a one-channel program](docs/runtime.md#fuse-a-one-channel-program)
- <a name="reuse-scratch-slots"></a>[Reuse scratch slots](docs/runtime.md#reuse-scratch-slots)
- <a name="export-an-asymmetric-collective-with-explicit-padding"></a>[Export an asymmetric collective with explicit padding](docs/runtime.md#export-an-asymmetric-collective-with-explicit-padding)

## CPU runtime replay

- <a name="inspect-and-replay-runtime-xml"></a>[Inspect and replay runtime XML](docs/replay.md#inspect-and-replay-runtime-xml)
- <a name="compare-source-and-runtime-execution"></a>[Compare source and runtime execution](docs/replay.md#compare-source-and-runtime-execution)
- <a name="set-an-explicit-numeric-width"></a>[Set an explicit numeric width](docs/replay.md#set-an-explicit-numeric-width)
- <a name="read-per-rank-binary-buffers"></a>[Read per-rank binary buffers](docs/replay.md#read-per-rank-binary-buffers)
- <a name="select-a-verified-runtime-program"></a>[Select a verified runtime program](docs/replay.md#select-a-verified-runtime-program)
- <a name="replay-a-full-aligned-message"></a>[Replay a full aligned message](docs/replay.md#replay-a-full-aligned-message)

## Python and verification

```python
from commscheduler import Request, Topology, compile_plan, replay_plan, validate

plan = compile_plan(Topology.preset("line", 3), Request("allgather", 1))
assert validate(plan).ranks == 3
assert replay_plan(plan, [[1], [2], [3]]).values == ((1, 2, 3),) * 3
```

Use `replay_runtime_program` to execute one XML iteration and
`replay_runtime_message` for a full aligned message. `replay_padded_message`
packs irregular input layouts and restores their logical output shapes.

Run these examples with `python examples/<script>.py` after installing the package. The examples marked exact use the `.[exact]` dependency. Each script prints its results as JSON.

| Script | Result |
| --- | --- |
| [author_ring.py](examples/author_ring.py) | Compile hand-authored transfers and sums, then replay compact XML. All three ranks get `[10, 49, 131]`. |
| [check_an_inplace_launch.py](examples/check_an_inplace_launch.py) | Prepare rank-local AllGather buffers and verify 73,737 results and offsets across two LL grid iterations. |
| [check_a_custom_launch.py](examples/check_a_custom_launch.py) | Check rank buffer sizes, relay scratch, and the four values delivered through a rank with empty logical buffers. |
| [choose_a_common_broadcast_route.py](examples/choose_a_common_broadcast_route.py) | Prove a broadcast route's worst-fabric time across two profiles, then check its XML values and origins (exact). |
| [compact_a_low_latency_ring.py](examples/compact_a_low_latency_ring.py) | Compare ordinary and compact AllGather blocks in LL and LL128, with separate input and output buffers. |
| [compact_an_exact_ring.py](examples/compact_an_exact_ring.py) | Synthesize a six-round capacity-one ring and retain one native block per rank by separating blocked forwarding fusions (exact). |
| [cost_a_named_fabric.py](examples/cost_a_named_fabric.py) | Preserve an AllToAll cost estimate while rebinding the profile after host reranking. |
| [distribute_alltoall.py](examples/distribute_alltoall.py) | Plan a two-host exchange in five rounds and replay the transposed values (exact). |
| [exchange_across_named_hosts.py](examples/exchange_across_named_hosts.py) | Resolve two saved GPU maps, plan an asymmetric exchange, and verify every XML output. |
| [exchange_on_visible_devices.py](examples/exchange_on_visible_devices.py) | Run the same fabric's four-rank communicator with an explicit visible GPU order and check every source offset. |
| [fit_hierarchical_scratch_budget.py](examples/fit_hierarchical_scratch_budget.py) | Export a two-host AllReduce under an eight-slot budget and replay each rank's result (exact). |
| [fit_repair_to_deadline.py](examples/fit_repair_to_deadline.py) | Prove how many original rounds can be kept at three different deadlines, then replay each repaired delivery (exact). |
| [fused_allreduce.py](examples/fused_allreduce.py) | Sum four ranks with two fabric transfers and replay the fused XML (exact). |
| [fused_reduce_scatter_without_scratch.py](examples/fused_reduce_scatter_without_scratch.py) | Accumulate each final ReduceScatter value in the owner's output with zero scratch slots. |
| [gather_with_padding.py](examples/gather_with_padding.py) | Gather to repeated roots with unequal output sizes, recovering logical values and input offsets from the packed XML. |
| [move_plan_after_gpu_renumbering.py](examples/move_plan_after_gpu_renumbering.py) | Match three renumbered GPUs by UUID, move their AllToAll, and restore all 18 values and original offsets. |
| [periodic_broadcast.py](examples/periodic_broadcast.py) | Trade one round of per-message latency for a shorter steady launch interval and replay three launches (exact). |
| [plan_for_fabric_variants.py](examples/plan_for_fabric_variants.py) | Plan one collective across two network variants and check its resource limits and outputs. |
| [prepare_a_collective_catalog.py](examples/prepare_a_collective_catalog.py) | Fit two typed AllReduce calls into 100 bytes of scratch per rank, then check their call layouts and outputs. |
| [profile_low_latency_exchange.py](examples/profile_low_latency_exchange.py) | Compare grouped and unit LL transfers at four sizes, including a two-byte tail grid, and replay the same outputs. |
| [publish_stock_runtime_config.py](examples/publish_stock_runtime_config.py) | Tighten two stock windows, publish native CommScheduler configuration, and replay the selected calls. |
| [relocate_a_runtime_catalog.py](examples/relocate_a_runtime_catalog.py) | Move a typed AllToAll catalog and verify its dispatch boundaries, values, and source offsets. |
| [relocate_native_reduce_scatter.py](examples/relocate_native_reduce_scatter.py) | Reuse two-channel in-place XML across a host rank change and verify all 30 values and 150 input contributors. |
| [repair_broadcast.py](examples/repair_broadcast.py) | Remove a directed link, keep the first two executable rounds, and check every delivered value and offset. |
| [repair_peer_exchange.py](examples/repair_peer_exchange.py) | Rerank an AllGather after a peer link is lost, reuse already delivered chunks, and restore all caller buffers (exact). |
| [replace_a_failed_gpu.py](examples/replace_a_failed_gpu.py) | Replace a departed GPU, preserve a broadcast round, and verify the rerouted values in the original input order (exact). |
| [replay_a_mutable_custom_sum.py](examples/replay_a_mutable_custom_sum.py) | Replay a custom receive-sum with zero scratch and identify the input chunk that the native call writes. |
| [replay_float_widths.py](examples/replay_float_widths.py) | Compare binary32 and binary64 rounding of the same aligned AllReduce. |
| [replay_inplace_shards.py](examples/replay_inplace_shards.py) | ReduceScatter and AllGather into the original rank buffers, with zero scratch and all contributors checked. |
| [replay_rank_buffers.py](examples/replay_rank_buffers.py) | Read big-endian rank inputs, replay AllReduce, and verify the published little-endian results. |
| [rerank_a_grouped_exchange.py](examples/rerank_a_grouped_exchange.py) | Move a batched AllToAll across an interleaved fabric order and check the payload, proxy steps, and 32 original offsets. |
| [rerank_fabric_exchange.py](examples/rerank_fabric_exchange.py) | Move an AllToAll across host rank orders and restore its logical outputs and contributors. |
| [reserve_checkpoint.py](examples/reserve_checkpoint.py) | Keep a checkpoint in its assigned round while routing a new broadcast through the other relay (exact). |
| [route_allreduce_by_numa.py](examples/route_allreduce_by_numa.py) | Derive leaders for a two-node NUMA topology, then replay the AllReduce and verify its cross-node transfers. |
| [route_around_peer_access.py](examples/route_around_peer_access.py) | Route a multi-host AllToAll through an alternate GPU when a saved peer probe excludes a direct link. |
| [route_periodic_broadcast.py](examples/route_periodic_broadcast.py) | Choose a different relay to launch every round and verify the three repeated messages (exact). |
| [select_broadcast_route.py](examples/select_broadcast_route.py) | Use a one-round shortcut for 384 bytes and a two-round relay for 4,800 bytes, then check both complete payloads. |
| [select_catalog_dtype.py](examples/select_catalog_dtype.py) | Load a catalog with equal-width FP16 and BF16 entries and check their selected protocols and values. |
| [verify_runtime_chunks.py](examples/verify_runtime_chunks.py) | Keep an AllReduce's values and input offsets while using smaller runtime XML chunks. |

Run `python -m unittest discover -s tests -v` for the offline suite.

To reproduce the CI coverage gate, install `coverage==7.18.0` and run `python -m coverage run -m unittest discover -s tests`, `python -m coverage combine`, and `python -m coverage report`. The gate requires 90% Python line coverage and includes subprocesses launched by CLI tests.

## Scope

CommScheduler accepts named dataflow programs and produces portable schedules for planning, inspection, and CPU replay. CSV and DOT are inspection formats, and `commscheduler-xml` lowers supported schedules for the runtime. Hardware launching and registration belong to the runtime integration.

This repository is distributed under the [MIT license](LICENSE).
