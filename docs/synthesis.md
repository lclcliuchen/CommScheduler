# Routing, proofs, and message sizes

Compare fixed routing policies, prove an objective within explicit bounds, and choose schedules for aligned call sizes. Run these commands from the repository root.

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
printf '%s\n' '[[3, 7], [], [], []]' | msccl replay schedule.json --inputs -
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

`export-portfolio-catalog --max-scratch-bytes` applies one reservation cap
to every entry using its own exact-size XML window. Add `--reuse-scratch`
or `--exact-scratch` to allocate smaller programs when their dependencies
allow it. If one size exceeds the cap, export reports the failing size
before creating the catalog directory. `--scratch-timeout-ms` bounds
each entry's exact allocation. See the [runtime memory formula](runtime.md#reuse-scratch-slots).
