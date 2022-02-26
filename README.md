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

## Topology and operation formats

Topology documents declare `msccl.topology/v2`. Each directed link has a positive `capacity` in chunks per round and a positive `cost` for route selection. The directed ring, bidirectional line, and complete graph are built in. [Weighted topology example](examples/weighted-topology.json)

To model links that share a switch, NIC, or half-duplex connection, add an optional `capacity_groups` array to the topology document. Each entry has a unique `name`, a positive integer `capacity` in chunks per round, and a list of existing directed `links` as `[source, target]` pairs. For example, this group limits the aggregate traffic in both directions between ranks 0 and 1 to one chunk per round.

```json
{
  "capacity_groups": [
    {"name": "half-duplex", "capacity": 1, "links": [[0, 1], [1, 0]]}
  ]
}
```

A transfer uses one unit of capacity on its link and one unit in every group that contains that link. The compiler schedules transfers against all applicable limits while retaining minimum-cost routes. The verifier checks each limit independently, and `msccl check` reports a `capacity_group_peaks` object with the highest observed load for every configured group.

Plans use `msccl.schedule/v2`. A plan embeds its topology and collective request, lists the operations in each round, and lists result slots by rank. Operations read values available at the start of a round and publish new slots at the end. The compiler uses minimum-cost paths for exchanges and directed distribution and reduction trees for the other collectives. Edge capacity constrains scheduling directly. Reported rounds describe this abstract execution model.

The verifier independently propagates the identity and multiplicity of each input chunk through the schedule. Every output must have exactly the collective's expected provenance. It checks missing links, link capacity, reads before writes, and attempts to overwrite slots before exposing results.

### Import an NVIDIA topology capture

```sh
nvidia-smi topo -m > gpu-topology.txt
msccl import-topology gpu-topology.txt -o topology.json
```

The importer reads a saved capture or standard input with `msccl import-topology -`. Planner ranks follow the GPU column order, so a header starting with `GPU2 GPU0` assigns rank 0 to `GPU2` and rank 1 to `GPU0`. The Python function `parse_nvidia_smi_topology(text)` returns the graph and that mapping in `gpu_labels`. NIC and affinity fields are parsed for alignment.

Each `NVn` cell maps to capacity `n` and cost 1. PCIe and system paths use capacity 1, with costs 2 through 6 for `PIX`, `PXB`, `PHB`, `NODE`, and `SYS`, respectively. These model weights support offline planning. Configure shared capacity groups explicitly and use hardware measurements for bandwidth and peer-access evaluation. [NVIDIA topology command reference](https://docs.nvidia.com/deploy/nvidia-smi/index.html#topology)

### Move a verified plan to equivalent ranks

```sh
msccl match-topology examples/isomorphism-source-topology.json examples/isomorphism-target-topology.json
msccl plan allgather --topology examples/isomorphism-source-topology.json -o source.json
msccl transplant source.json examples/isomorphism-target-topology.json -o target.json
```

The mapping lists the target rank for each source rank in order. Matching
checks directed edges, their capacities and costs, and the full membership of
each shared capacity group. Search returns `incomplete` if it exhausts its
state budget. Supply a known mapping with `--mapping` to verify and use it
directly. Transplanting relabels stock collective layouts as well as operations
and checks the new plan's output provenance.

### Repair a schedule after a topology change

```sh
msccl plan broadcast --root 0 --chunks 4 \
  --topology examples/replan-base-topology.json -o original.json
msccl replan original.json examples/replan-failed-topology.json -o repaired.json
msccl check repaired.json
```

Repair preserves the longest executable prefix and each original result slot.
Later rounds respect the new link and shared capacity limits. A transfer that
lost its link can use an available directed path while retaining its logical
destination. Use `--details` to include the first conflict, preserved rounds,
and transfer counts. Use `--allow-relabel` when the physical change is a rank
renumbering and apply the verified rank mapping to the caller's buffers.

Use `--exact-suffix` with the optional `.[exact]` solver dependency to prove
the fewest remaining transfers, then the fewest suffix rounds among those
schedules. It retains the same longest executable prefix and can use its
resident copies and partial sums. For reductions, the search preserves each
original output's ordered expression, including grouping and operand order.
It can relocate a reduction or route its result to new slots.

`--max-rounds` bounds the whole plan and `--max-extra-transfers` bounds
traffic above the previous suffix. `--timeout-ms` defaults to 10,000.
`--details` includes the proved counts and the prefix-produced slots used by
the new suffix or exposed in its results. The proof covers schedules built
from the original output expressions. Infeasible budgets, solver limits,
and unfinished searches return errors.

## Compare routing strategies

```sh
msccl plan allreduce --topology topology.json --chunks 8 --routing compare -o schedule.json
msccl check schedule.json
```

The default `cost` routing uses the sum of link costs. Request `--routing compare` in the CLI or `routing="compare"` in `compile_plan` to build three fixed candidates. Their routes minimize link cost, hop count, or the sum of inverse link capacity. The capacity weight of a link uses the smallest limit of its own capacity and the capacities of its groups.

The planner independently verifies all three schedules, then selects the one with the fewest rounds, followed by the fewest transfers and the lowest total link cost across those transfers. A complete tie keeps the earliest candidate in the above order. The comparison models round counts and resource use on the given topology. Candidate search is limited to the three routing policies. For reductions, the selected routes can also change the order of floating-point additions.

## Prove the minimum round count

Install the optional Z3 backend and select exact routing for a small collective.

```sh
python -m pip install '.[exact]'
msccl plan broadcast --topology examples/diamond-topology.json --root 0 --chunks 2 \
  --routing exact --max-rounds 2 -o schedule.json
msccl check schedule.json
printf '%s\n' '[[3, 7], [], [], []]' | msccl simulate schedule.json --inputs -
```

The four ranks each receive `[3, 7]`. The two chunks take different routes to the final rank and arrive in two rounds. The three heuristic routing policies take three rounds on this topology. One round is impossible because the final rank is two links from the root.

Use `--routing exact` or `compile_plan(..., routing="exact")` for the built-in collectives and custom copies or sums. The solver records each value by the input slots contributing to it. A reduction reads disjoint partials already available on one rank, includes each requested contribution exactly once, and publishes one new value. The solver counts both transfers and local reductions according to `msccl.schedule/v2`. Every operation reads from the start of its round and publishes at the end. Parallel local reductions can share inputs, and ranks can retain every value. Directed link and shared capacity limits apply to the transfers in each round.

The solver rules out smaller horizons using directed paths, the required local reduction, certified cut capacities, or an unsatisfiable model. It checks the resulting schedule with the independent verifier. The objective is the number of abstract rounds. Different Z3 versions may choose different routes or reduction trees with the same minimum round count. Arithmetic order follows the selected reduction tree, so floating-point sums may differ from the heuristic schedule.

For a two-rank `allreduce` with one chunk per rank, both ranks can exchange their inputs in the first round and reduce locally in the second. The pinned upstream solver expresses combination implicitly at the receiving address and reports one network step for this example. Both schedules produce the same sums. [Upstream path encoding](https://github.com/microsoft/msccl-tools/blob/8805365846b3769ebf3174286d89a4dd22f4fb9e/msccl/path_encoding.py)

`--max-rounds` (Python `max_rounds`) bounds the requested round count. The default upper bound is serialized delivery of the inputs followed by reductions at the destinations. `--timeout-ms` (Python `timeout_ms`) gives the search a default budget of 10,000 milliseconds. The exact planner limits the input layout to 100,000 rank and slot entries and bounds its model to 100,000 estimated terms. The reduction search includes every useful subset of contributors within that budget, so model size grows with contributor count. If a resource limit or incomplete solver result prevents a proof, planning fails with a diagnostic and the previous output file remains intact.

### Inspect certified topology bounds

```sh
msccl bounds --collective allreduce --chunks 2 \
  --topology examples/bounds-half-duplex-topology.json
```

The two directed links share one transfer slot per round. Each direction must carry two independent input chunks, so the cut certificate proves at least four rounds. The report also gives a one-hop network step bound and a transfer cost bound of 20 from the directed link weights. Transfer cost sums the routing weight of each transmitted chunk. Round capacity is measured in whole chunk transmissions per round.

The path certificate gives a hop potential per rank and adds one local round when the selected output needs a sum. Each cut certificate lists logical output offsets whose source projections are linearly independent over GF(2). One aggregate message can carry several input contributions, and repeated outputs across the same cut can share that message. Counting independent projections gives the number of crossings required in each direction. Individual link limits and shared group limits cover those crossings, including a group that limits both directions together.

Use `--collective` for stock requests or `--spec` for custom provenance. The search visits cuts in order of smaller side size. `complete` means the scan finished within the work budget. `incomplete` keeps the certificates established so far, and `unreachable` contains a closed directed cut with positive demand and zero capacity. The certificate covers can be conservative, because the search uses a greedy cover for overlapping capacity groups. `certify_bounds(topology, request, max_work_items=250000)` and `validate_bounds(topology, request, result)` expose generation and checking in Python. Exact routing and frontier analysis use a bounded cut scan before solving for feasible schedules.

The pinned upstream tools report separate hop and fractional network-load bounds. The local report uses the fixed chunk count, whole-round capacities, and explicit local reduction work. [Upstream step bound](https://github.com/microsoft/msccl-tools/blob/8805365846b3769ebf3174286d89a4dd22f4fb9e/msccl/steps_bound.py) · [Upstream round bound](https://github.com/microsoft/msccl-tools/blob/8805365846b3769ebf3174286d89a4dd22f4fb9e/msccl/rounds_bound.py)

### Prove round and transfer tradeoffs

```sh
msccl frontier --topology examples/pareto-topology.json \
  --spec examples/pareto-collective.json --max-rounds 5 --timeout-ms 10000
```

For a fixed topology and chunking, the frontier lists plans that minimize
rounds and link-chunk transmissions. The example proves two points with
two rounds and four transmissions or three rounds and three transmissions.
Every reported plan has verified outputs and capacity limits. Use
`--collective` with built-in requests or `--spec` for explicit input origins.
The result gives `proven_through` and the termination reason. A time or model
limit can return a proven prefix. Python exposes the same behavior through
`compile_pareto_frontier(topology, request, max_rounds=5, timeout_ms=10000)`.

### Estimate a schedule at the call's message size

```sh
msccl select-plan examples/performance-shortcut.json examples/performance-relay.json \
  --profile examples/performance-broadcast-profile.json --count 1200 --element-bytes 4
```

In this profile, the one-round broadcast estimate is 1,384 ns for 384 bytes, compared with 2,224 ns for the two-round relay. At 4,800 bytes, the relay estimates 4,800 ns and the one-round plan estimates 5,800 ns. The two plans carry the same number of bytes through the network. The direct plan uses a slower link, and the relay's first round is limited by its shared root port. Both estimates are 3,400 ns at 2,400 bytes.

The performance profile binds startup times in integer nanoseconds and rates in bytes per second to every directed link and shared group of one topology. `Link.cost` remains the routing weight used to build a plan. Each verified round prices the bytes sent through each active link and shared group. Reductions use a per-rank startup time and a rate in scalar additions per second. The slowest active resource and optional `round_overhead_ns` determine when the round publishes its values. Service is rounded up to whole nanoseconds. These results are model estimates from the supplied profile. The SCCL reference models a step count and normalized bandwidth rounds separately. [SCCL cost model](https://arxiv.org/pdf/2008.08708#page=6) · [Pinned upstream step and round semantics](https://github.com/microsoft/msccl-tools/blob/8805365846b3769ebf3174286d89a4dd22f4fb9e/SYNTHESIS.md#steps-and-rounds)

`estimate-cost` reports elapsed time and resource work by round for one schedule. `select-plan` validates every candidate against the same topology and collective contract, reports misaligned chunkings, and selects the lowest duration estimate. Ties follow candidate order. `--format schedule` writes the selected plan. Built-in requests use `--count`, with per-peer counts for AllToAll and per-rank receive counts for ReduceScatter. Custom requests use `--elements-per-chunk` and compare matching provenance contracts. `--element-bytes` supplies the scalar width. The Python functions `read_performance_profile`, `estimate_plan_cost`, and `select_plan_by_cost` expose the same analysis and work budget.

### Synthesize for a call size

```sh
msccl solve-cost --collective broadcast --root 0 --chunks 1 2 3 \
  --profile examples/performance-broadcast-profile.json --count 1200 --element-bytes 4 \
  --max-rounds 2 --timeout-ms 2000
```

The solver chooses transfer routes, reduction operands, and their rounds together. It proves a minimum modeled duration within the requested round cap for each aligned chunk count. The 4,800-byte broadcast finishes in an estimated 4,400 ns by sending one chunk on the shortcut and relaying two others. At 384 bytes the single-round shortcut remains optimal. An independent cost pass checks each returned schedule's timing, provenance, and capacity usage.

`--chunks` defines the finite chunk-count search for built-in requests. A custom `--spec` defines its chunk layout, and its `--elements-per-chunk` sets the scalar count in each chunk. The report lists each chunking's proven time interval or the reason its search stopped. Time and work budgets apply across all chunkings. An incomplete result can include a verified incumbent. `--format schedule` writes a plan when the minimum is proved. Python exposes the same search through `synthesize_plan_by_cost(request, profile, ...)`.

### Synthesize a message-size portfolio

```sh
msccl solve-portfolio --collective broadcast --root 0 --chunks 1 2 3 \
  --profile examples/performance-broadcast-profile.json --message-bytes 384 400 2400 4800 \
  --element-bytes 4 --max-rounds 2 --timeout-ms 2500 -o broadcast-portfolio.json
msccl check-portfolio broadcast-portfolio.json --reprove-timeout-ms 2500
msccl select-portfolio broadcast-portfolio.json --message-bytes 4800 -o broadcast-large.json
```

Message bytes measure the largest per-rank input or output buffer. For AllGather, AllToAll, and ReduceScatter, divide these bytes by both the scalar width and the rank count to obtain the call count. For custom layouts, divide by the scalar width and the largest number of chunks in a rank's input or output. Each size must yield a whole call count or chunk width. A point records which chunkings divide that count. The solver accepts up to 128 distinct sizes and covers those exact sizes.

`solve-portfolio` reuses provenance and capacity constraints for each chunking across the listed sizes. One time limit and one work budget cover the entire search in increasing byte order. Equal-cost chunkings select the smaller chunk count. The JSON includes the profile, collective, round cap, per-layout bounds, and content-addressed plan witnesses. `check-portfolio` verifies the saved plans and recalculates their costs. `--reprove-timeout-ms` runs a fresh solve for claimed minima and proven infeasibility and reports the sizes it could establish. `select-portfolio` requires a proven point. Python exposes `synthesize_cost_portfolio`, `read_cost_portfolio`, `verify_cost_portfolio`, and `select_portfolio_plan`. The synthesis callback `cancel` stops between solver checks and preserves previous results.

```sh
msccl solve-portfolio --collective allgather --chunks 1 2 \
  --profile examples/performance-allgather-profile.json --message-bytes 64 128 256 \
  --element-bytes 4 --max-rounds 2 --timeout-ms 2500 -o allgather-portfolio.json
msccl export-portfolio-catalog allgather-portfolio.json allgather-runtime
msccl select-runtime allgather-runtime/catalog.json allgather --ranks 2 --count 16 --element-bytes 4
```

Catalog export uses exact half-open byte windows, one per listed size, and checks every entry with the runtime reader and selector. Use the portfolio's scalar width in catalog queries. All sizes need a proven plan compatible with the legacy XML exporter. Fixed-root broadcast remains available through `select-portfolio`. The catalog carries schedules based on the configured cost model. Its export and checks run on the CPU.

Pass `--dtype` to `export-portfolio-catalog` to qualify every entry. Repeat it for each allowed datatype. The width must match the byte width modeled in the portfolio. A two-byte portfolio can carry `--dtype float16 --dtype bfloat16`. Use the corresponding datatype in `select-runtime` after export.

## Collectives and chunk order

| Collective | Inputs per rank | Outputs per rank |
| --- | --- | --- |
| `allgather` | N chunks | N per source rank, in source order |
| `allreduce` | N chunks | N sums across ranks |
| `alltoall` | N per destination, in destination order | N per source, in source order |
| `broadcast` | N at `--root`, empty elsewhere | N chunks from the root |
| `reduce-scatter` | N per owner, in owner order | N sums owned by this rank |

N is the value of `--chunks`. The CPU reference interpreter accepts finite integer and floating-point values. It follows the generated reduction tree's operand order.

### Rooted, prefix, and multiroot collectives

Use `reduce`, `gather`, or `scatter` with a single `--root` rank. `scan`
returns each inclusive rank prefix. The multiroot variants use `--roots` in
lane order. A repeated rank contributes or receives multiple distinct lanes.
For example, `--roots 2 0 2` places the first and third lanes at rank 2.

```sh
msccl topology complete --ranks 3 -o topology.json
msccl plan scan --topology topology.json -o prefix.json
printf '%s\n' '[[2], [5], [-1]]' | msccl simulate prefix.json --inputs -
```

The outputs are `[[2], [7], [6]]`. The compiler encodes these collectives as
provenance requests. Both the plan and frontier commands use the same contracts.
`stock_request(kind, ranks, chunks, root=...)` and `roots=[...]` build these
contracts in Python. The Simple runtime XML exporter accepts contracts with
uniform input and output layouts, subject to its legacy buffer limits.

## Define a custom collective

When output shapes or ownership vary by rank, use a `msccl.collective/v2` document. Set `input_counts` to the number of initial slots at each rank. In `output_sources`, provide one row per rank and a list of input slots for every desired output. Each slot is a zero-based `[rank, index]` pair. An output copies one input or sums several distinct inputs. Individual ranks can have empty input or output rows.

```sh
cat > collective.json <<'JSON'
{
  "format": "msccl.collective/v2",
  "input_counts": [1, 1, 0],
  "output_sources": [[], [], [[[0, 0], [1, 0]], [[1, 0]]]]
}
JSON
msccl topology line --ranks 3 -o topology.json
msccl plan-custom collective.json --topology topology.json --routing compare -o schedule.json
msccl check schedule.json
printf '%s\n' '[[4], [6], []]' | msccl simulate schedule.json --inputs -
```

The result is `[[], [], [10, 6]]`. The planner reuses previously delivered inputs across outputs and performs sums at the destination. Only requested input-to-output paths need to be reachable. The schedule embeds the specification so the checker can verify output order and provenance separately from the numerical values. The specification describes copies and sums of original input slots, with no executable callbacks or runtime-specific launch instructions.

In Python, pass a `CustomRequest(input_counts, output_sources)` and use `Slot(rank, index)` for each source. `compile_plan`, `validate`, and `simulate` use the same entry points as the built-in collectives.

## Plan a hierarchical collective

Declare a disjoint partition of the ranks and a leader in each group. The planner reduces within each group, uses directed paths to combine the group contributions, and distributes the summed chunks to their destinations. It accounts for link limits and shared capacities throughout the schedule. The resulting plan works with `check`, `simulate`, and `export`.

```sh
msccl topology line --ranks 4 -o topology.json
msccl plan-hierarchical allreduce --topology topology.json \
  --hierarchy examples/hierarchy-two-groups.json -o hierarchical.json
printf '%s\n' '[[5], [3], [10], [11]]' | msccl simulate hierarchical.json --inputs -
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

### Compose AllToAll across hosts

```sh
msccl plan-distributed-alltoall --topology examples/distributed-two-rail-topology.json \
  --hierarchy examples/hierarchy-two-groups.json --format witness -o exchange.json
msccl check-distributed exchange.json
```

The distributed planner first builds a local AllToAll for each host. Supply `--local-template` to reuse a verified AllToAll schedule across equally sized hosts, with local rank IDs mapped in ascending physical-rank order. The planner keeps each used template route and its earliest send rounds. For inter-host traffic it evaluates actual egress and ingress gateways, schedules a directed fabric transfer, and distributes the payload within the receiving host. Several gateway links can carry different lanes. Link limits and shared capacity groups apply to the combined schedule, including groups that cover both local and fabric links.

`--mode pipelined` places each dependency as soon as its route and shared resources permit. `--mode staged` uses the same routes and orders local transfers and egress before fabric sends, then ingress. The two-rail example schedules 16 transfers in six pipelined rounds or seven staged rounds. `--allow-relay` permits a directed path through intermediate hosts for a pair without a direct host route. The default schedule output works with `check`, `simulate`, and XML export. Witness output additionally records each off-diagonal lane's rank path and transmission rounds. `check-distributed` reconstructs the paths from the plan, checks every capacity and output origin, and verifies the phase boundaries for staged schedules.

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

## Author a schedule

Use an `msccl.program/v2` document when you want to choose the transfers and reduction tree. The [three-rank ring program](examples/ring-program.json) reduces three chunks in two hops each, then distributes the sums in two more hops. Its [directed topology](examples/ring-shared-topology.json) limits each link to one chunk and the shared fabric to two chunks per round.

```sh
msccl compile examples/ring-program.json --topology examples/ring-shared-topology.json -o ring.json
msccl check ring.json
printf '%s\n' '[[2, 13, 41], [3, 17, 43], [5, 19, 47]]' | msccl simulate ring.json --inputs -
msccl compile examples/ring-program.json --topology examples/ring-shared-topology.json \
  --format msccl-xml -o ring.xml
```

The plan has six rounds, twelve transfers, six local sums, and a shared fabric peak of two chunks per round. Every rank gets `[10, 49, 131]`. Each CPU input scalar represents one chunk.

- `tensors` declare a name, a numeric `dtype`, a shape, and a partition into equal contiguous chunks. All input chunks in a program share a dtype and element count. The named declarations guide compilation. The runtime caller supplies the corresponding buffer layout and datatype.
- `inputs` name initial values by rank, tensor, and zero-based chunk index. Their order at each rank is the input-slot order of the collective request.
- A `send` reads a named value and produces a fresh name on the target rank across one directed link. A `sum` takes two or more names on one rank. All operands must refer to the same logical tensor chunk and contain disjoint original contributions.
- `outputs` list the requested value names at each rank in collective output order. The standard plan verifier checks the result against the built-in request or embedded custom specification.

Operations can reference values declared later. Operand reads imply a dependency, and `after` adds dependencies on other named operations. Each dependency crosses a round boundary. A zero-based `round` fixes an operation in place. A `deadline` sets the latest inclusive round. Both schedulers enforce dependencies, link capacities, shared capacity, pins, and deadlines. Specify rounds and deadlines below 100,000. The default greedy scheduler places ready operations at the earliest permitted round, prioritizing tighter deadlines and using declaration order for ties.

```sh
python -m pip install '.[exact]'
msccl compile examples/ring-program.json --topology examples/ring-shared-topology.json \
  --scheduling exact --max-rounds 12 --timeout-ms 10000 -o ring-exact.json
```

The optional exact scheduler finds the minimum round count for the supplied operations and paths. It uses a bounded, single-thread solver and validates the resulting schedule. A timeout reports the search outcome without claiming a minimum. The Python API exposes the same options on `compile_program`.

Rounds and `after` constraints shape the offline plan. XML lowering preserves data dependencies and ordered peer traffic. Cross-rank synchronization for custom barriers or control-only dependencies requires a runtime interface outside this exporter.

The Python API provides `TensorSpec`, `InputValue`, `Send`, `Sum`, and `ScheduleProgram`. Use `read_program(document)` to read decoded JSON, `program_document(program)` to serialize it, and `compile_program(topology, program)` to obtain a checked `Plan`.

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
