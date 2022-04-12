# Multi-host collective planning

Map ranks to host groups, bound fabric transfers, and check the witness for each exchange or reduction. Run these commands from the repository root.

## Plan a hierarchical collective

Declare a disjoint partition of the ranks and a leader in each group. The planner reduces within each group, uses directed paths to combine the group contributions, and distributes the summed chunks to their destinations. It accounts for link limits and shared capacities throughout the schedule. The resulting plan works with `check`, `replay`, and `export`.

```sh
msccl topology line --ranks 4 -o topology.json
msccl plan-hierarchical allreduce --topology topology.json \
  --hierarchy examples/hierarchy-two-groups.json -o hierarchical.json
printf '%s\n' '[[5], [3], [10], [11]]' | msccl replay hierarchical.json --inputs -
```

Each rank gets `[29]`. Use `reduce-scatter` with the same rank groups to give each rank its corresponding summed chunks. In Python, use `read_hierarchy(document)` and `compile_hierarchical_plan(topology, request, groups)`.

For `alltoall`, each rank contributes `--chunks` chunks per destination. The
planner keeps same-group exchanges inside that group when possible. Cross-group
exchanges use the two group leaders and the least-cost directed paths between
them, which may cross intermediate groups. `--fallback global` routes across
the full topology for a pair whose hierarchy route is unavailable. Use
`--fallback error` to require the hierarchy for every pair.

```sh
msccl plan-hierarchical alltoall --chunks 2 \
  --topology examples/hierarchy-directed-topology.json \
  --hierarchy examples/hierarchy-two-groups.json --fallback error -o exchange.json
msccl check exchange.json
```

### Optimize a hierarchical reduction

```sh
msccl plan-hierarchical allreduce --routing exact --max-rounds 6 \
  --topology examples/hierarchy-shared-rails-topology.json \
  --hierarchy examples/hierarchy-two-groups.json -o hierarchical.json
msccl check-hierarchical hierarchical.json --hierarchy examples/hierarchy-two-groups.json
```

The exact mode chooses local reducers and directed gateway routes for each chunk of AllReduce or ReduceScatter. A fabric transmission can carry a complete host sum or a combination of complete host sums. A partial host sum stays inside its host. Transfers and local reductions publish at round boundaries, with all directed link and shared group limits enforced together. The solver proves the minimum number of rounds within the requested horizon and then minimizes fabric transfers for that round count.

The shared-rail example takes six rounds with fixed leaders. Exact search finds four rounds with four fabric transfers. Adding `--max-fabric-transfers 2` finds five rounds. `--format report` records both bounds on fabric transfers and the provenance of every cross-host transfer. The time and model work budgets bound the search. If the time budget expires after proving the round minimum, the report retains the verified plan and marks the fabric minimum as unproved. In Python, use `compile_exact_hierarchical_reduction` and `validate_hierarchical_reduction`.

### Fuse peer receives with local sums

```sh
msccl plan-fused allreduce --max-steps 2 \
  --topology examples/hierarchy-shared-rails-topology.json -o fused.json
msccl check-fused fused.json
msccl export-fused fused.json -o fused.xml
msccl export-fused fused.json --format schedule -o portable.json
```

The fused planner searches AllReduce or ReduceScatter with one current accumulator per rank and chunk. Each step can receive at most one peer contribution per rank and chunk. Both operands come from the start of that step, and a receive publishes their sum in a fresh slot. The solver proves the minimum step count within the supplied bound. Directed link and shared capacity limits apply to every step. A directed topology can support a general collective plan while admitting no plan under the single-accumulator rules. Use `msccl plan` for general routing in that case.

The shared-rail AllReduce requires two fused steps for one chunk. The portable schedule expands each fused step into separate transfer and reduction rounds. The Simple XML export emits each peer send and its `rrc` receive-reduce-copy operation directly. The receiver reads its previous accumulator and writes a different buffer address, including on links where both peers send in the same step. The runtime reader checks peer order, buffer dependencies, and output origins. The step count describes the model. Use `compile_fused_reduction`, `validate_fused_reduction`, and `export_fused_reduction_xml` from Python.

### Budget transfer rounds across fused steps

```sh
msccl plan-fused allreduce --chunks 2 --max-steps 2 --max-wire-rounds 4 \
  --topology examples/hierarchy-shared-rails-topology.json -o packed.json
msccl check-fused packed.json
msccl export-fused packed.json --format schedule -o packed-schedule.json
```

With `--max-wire-rounds`, the planner can place transfers in several capacity-limited rounds within one dependency step. Those transfers all read the step-start accumulators. The search first minimizes dependency steps within the requested bounds and then minimizes total wire rounds. The shared-rail example uses two dependency steps and four wire rounds. Its default one-wire-round-per-step schedule uses four dependency steps. `check-fused` reports both counts. In Python, pass `max_wire_rounds` to `compile_fused_reduction`.

Every transfer has a wire-round index, with zero as the trace document's default. The verifier applies each directed link and shared capacity group in every wire round, including groups that overlap. The portable schedule emits the wire rounds in order followed by the local reductions for that step. The Simple XML keeps peer ordering and data dependencies for the same values. The wire-round count describes capacity in the portable plan. [Pinned upstream step and round model](https://github.com/microsoft/msccl-tools/blob/8805365846b3769ebf3174286d89a4dd22f4fb9e/SYNTHESIS.md#steps-and-rounds)

### Limit fabric traffic in a fused reduction

```sh
msccl plan-fused allreduce --max-steps 3 --max-fabric-transfers 2 \
  --topology examples/hierarchy-shared-rails-topology.json \
  --hierarchy examples/hierarchy-two-groups.json -o hosted.json
msccl check-fused hosted.json
msccl export-fused hosted.json -o hosted.xml
```

The host partition covers every rank. A directed handoff between hosts carries the complete contribution of each host it represents. The planner can choose any gateway that the topology permits. Once a gateway holds a complete result, it can copy that chunk to another rank. The receiving rank publishes the received result in a fresh slot. The XML uses `rrc` to combine disjoint inputs and `r` for a complete result copy. The trace retains the partition and its fabric transfer cap for verification after export.

The example proves three dependency steps and two fabric transfers for one chunk. With `--chunks 2 --max-fabric-transfers 4 --max-wire-rounds 3`, both chunks finish in three dependency steps and three wire rounds. `check-fused` reports the fabric transfer count for partitioned plans. Python exposes the same options through `hosts` and `max_fabric_transfers` on `compile_fused_reduction`.

Add `--reuse-scratch` or `--exact-scratch` to `export-fused` to reuse
retired accumulator storage while preserving every `rrc` operation's two
distinct addresses. `--max-scratch-slots` applies per rank. These options
also work when `plan-fused` emits XML directly. In Python, pass
`exact_scratch=True` to `export_fused_reduction_xml`.

Use `--accumulate-in-output` to store a fused reduction chain in its final
output slot when each intermediate accumulator is read only by the next
reduction. An intermediate value that also supplies a peer transfer keeps
its own storage. Each receive keeps its data dependency, and all caller
inputs stay read-only. Combine this with `--max-scratch-slots` to enforce a
per-rank budget on the intermediates that still need scratch. In Python,
use `accumulate_in_output=True`.

Run `python examples/fused_reduce_scatter_without_scratch.py` for a four-rank
ReduceScatter with three receives into each output. It fits a zero-slot budget
and checks all four values and their original contributors with CPU replay.

### Compose AllToAll across hosts

```sh
msccl plan-distributed-alltoall --topology examples/distributed-two-rail-topology.json \
  --hierarchy examples/hierarchy-two-groups.json --format witness -o exchange.json
msccl check-distributed exchange.json
```

The distributed planner first builds a local AllToAll for each host. Supply `--local-template` to reuse a verified AllToAll schedule across equally sized hosts, with local rank IDs mapped in ascending physical-rank order. The planner keeps each used template route and its earliest send rounds. For inter-host traffic it evaluates actual egress and ingress gateways, schedules a directed fabric transfer, and distributes the payload within the receiving host. Several gateway links can carry different lanes. Link limits and shared capacity groups apply to the combined schedule, including groups that cover both local and fabric links.

`--mode pipelined` places each dependency as soon as its route and shared resources permit. `--mode staged` uses the same routes and orders local transfers and egress before fabric sends, then ingress. The two-rail example schedules 16 transfers in six pipelined rounds or seven staged rounds. `--allow-relay` permits a directed path through intermediate hosts for a pair without a direct host route. The default schedule output works with `check`, `replay`, and XML export. Witness output additionally records each off-diagonal lane's rank path and transmission rounds. `check-distributed` reconstructs the paths from the plan, checks every capacity and output origin, and verifies the phase boundaries for staged schedules.

Use `compile_distributed_alltoall(topology, groups, chunks=1)` and `validate_distributed_alltoall(result)` in Python. `--max-work-items` bounds the work of each synthesis mode. [Pinned upstream direct distributor](https://github.com/microsoft/msccl-tools/blob/8805365846b3769ebf3174286d89a4dd22f4fb9e/msccl/distributors/greedy_alltoall.py) · [Pinned upstream relay distributor](https://github.com/microsoft/msccl-tools/blob/8805365846b3769ebf3174286d89a4dd22f4fb9e/msccl/distributors/alltoall_subproblem.py)

#### Prove the minimum for the available gateway routes

```sh
python -m pip install '.[exact]'
msccl plan-distributed-alltoall --topology examples/distributed-two-rail-topology.json \
  --hierarchy examples/hierarchy-two-groups.json --mode exact --max-rounds 6 \
  --format witness -o exact-exchange.json
msccl check-distributed exact-exchange.json
```

The two-rail example completes in five rounds with 16 transfers. The exact mode chooses one candidate route per lane and schedules each hop under directed and shared capacities. Its search covers the reusable local paths with their earliest send rounds, the candidate paths through each eligible gateway link, and the relay fallback if enabled. The minimum applies to this finite route set. The objective is round count. Different solver versions may choose different routes with the same minimum.

Set `--max-rounds` to bound the exact search. `--timeout-ms` defaults to 10,000 milliseconds, and the work budget covers route and model preparation. A horizon ruled out by the constraints, an incomplete solver result, and a resource limit have distinct diagnostics. `check-distributed` independently verifies the selected schedule. Rerun synthesis with the same topology, hierarchy, template, and bounds to reproduce the optimization proof. Python accepts `mode="exact"`, `max_rounds=6`, and optional `timeout_ms` on `compile_distributed_alltoall`.
