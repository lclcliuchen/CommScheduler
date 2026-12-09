# Repeated, staged, and concurrent collectives

Combine collective stages, share the fabric across jobs, or find a sustainable launch interval for repeated messages. Run these commands from the repository root.

## Expand plans across message instances

```sh
commscheduler topology complete --ranks 2 -o topology.json
commscheduler plan alltoall --topology topology.json --chunks 2 -o transfer.json
commscheduler expand transfer.json --instances 3 --layout interleaved -o transfer-expanded.json
commscheduler check transfer-expanded.json
```

Each instance repeats the input-to-output dependencies. The default blocked layout keeps the chunks of one instance adjacent within each peer segment. Interleaved layout places all instances of a chunk next to each other. For a custom collective, each rank's input and output extents set its segment widths.

Expansion assigns new buffers and schedules transfers against the original link and shared capacity limits. It checks the input plan, buffer extents, output sources, and the resulting schedule. The default work budget is one million items and can be set with `--max-work-items`. The Python entry point is `expand_plan_instances(plan, instances, layout="blocked")`.

## Repeat a collective at a steady launch interval

```sh
commscheduler plan broadcast --root 0 --chunks 1 \
  --topology examples/pipeline-shared-ends-topology.json -o broadcast.json
commscheduler plan-pipeline broadcast.json --max-interval 3 --max-latency 4 -o periodic.json
commscheduler check-pipeline periodic.json --reprove-timeout-ms 2500
commscheduler expand-pipeline periodic.json --instances 3 -o batched.json
commscheduler export-padded batched.json -o batched-runtime.json
```

The periodic planner repeats the same collective route for each message. Each launch follows the witness's operation offsets. If two offsets have the same remainder when divided by the launch interval, those operations share one physical phase in steady state. The solver checks directed links, shared groups, the optional local reduction budget, and every operation dependency. It minimizes the launch interval and then the per-instance latency, subject to both supplied bounds. `--preserve-rounds` retains barriers between source rounds. A fresh proof from `check-pipeline` uses the saved pattern's actual latency as its cap.

The example's first and final hops share one resource. A three-round latency budget requires a three-round launch interval. Allowing a fourth latency round moves the final hop to the other phase and reduces the launch interval to two. Three launches finish in eight rounds, with each rank's message buffers concatenated in launch order. `expand-pipeline --format witness` writes all per-job operations and placements for `check-workload`. Use `compile_pipeline`, `validate_pipeline`, and `materialize_pipeline` from Python. These round counts describe the capacity model. Actual throughput depends on runtime execution.

### Choose routes for repeated launches

```sh
commscheduler solve-pipeline --collective broadcast --root 0 \
  --topology examples/pipeline-alternate-relay-topology.json \
  --max-interval 2 --max-latency 2 -o routed-periodic.json
commscheduler check-pipeline routed-periodic.json --reprove-timeout-ms 2500
commscheduler expand-pipeline routed-periodic.json --instances 3 -o routed-batch.json
```

`solve-pipeline` starts with a collective request and picks both the transfer routes and their repeated phases. In the diamond example, the cheaper path to rank 3 shares a resource with a required transfer to rank 1. Keeping that path needs two launch rounds. Joint synthesis picks the other path and proves an interval of one round at the same two-round latency. Three launches finish in four rounds. The witness records joint routing so a fresh proof searches the same route space. Use `synthesize_pipeline(topology, request, ...)` from Python.

## Compose collective stages

```sh
commscheduler topology complete --ranks 2 -o topology.json
commscheduler plan reduce-scatter --chunks 2 --topology topology.json -o scatter.json
commscheduler plan allgather --chunks 2 --topology topology.json -o gather.json
commscheduler compose scatter.json gather.json -o allreduce.json
commscheduler check allreduce.json
```

The composer connects each stage's rank outputs to the next stage's rank inputs. Stages must have the same topology and matching handoff sizes. The reduced chunks can move on to the gather as soon as their dependencies and link capacity allow. A reduce-scatter followed by a matching allgather becomes an allreduce. Other combinations derive a custom contract from the verified original inputs, or you can supply an explicit custom contract with `--spec`. Use `compose_plans(stages)` from Python.

## Schedule independent collectives together

```sh
commscheduler plan-workload examples/workload-gradient-exchange.json --max-rounds 2 -o workload.json
commscheduler check-workload workload.json --reprove-timeout-ms 2500
commscheduler check-workload workload.json --format schedule -o workload-schedule.json
printf '%s\n' '[[2, 3, 10], [5, 7, 20]]' | commscheduler replay workload-schedule.json --inputs -
```

A workload lists independent collectives on one topology. Each job supplies a built-in or custom collective `request`, or an existing `plan` with fixed routes. The planner assigns job operations to rounds under the shared directed link and capacity group limits. It proves the shortest combined schedule within `--max-rounds` for the selected job routes. Jobs can set a zero-based `release` and an exclusive `deadline`. `preserve_rounds` keeps barriers between the source plan's nonempty rounds. `--max-reductions-per-rank` adds a local operation budget for each rank in each round.

The gradient example overlaps AllGather traffic with the local sums from ReduceScatter and completes both jobs in two rounds. Each rank's input and output buffers concatenate the jobs in manifest order. The example returns `[[7, 10, 20], [10, 10, 20]]`. The witness records every operation's assigned round. The verifier reconstructs the combined provenance and checks job windows, barriers, and capacities. `--reprove-timeout-ms` establishes the minimum again under a fresh time budget. The exported schedule uses the standard `check`, `export`, and padding commands.

`examples/workload-shared-port.json` broadcasts from both ends of a directed line. Its shared middle port requires three rounds. In Python, use `WorkloadJob`, `compile_workload`, and `validate_workload`. Use `place_workload` to verify user-supplied round assignments.

### Synthesize routes together

```sh
commscheduler plan-workload examples/workload-alternate-relays.json --routing joint \
  --max-rounds 2 -o routed.json
commscheduler check-workload routed.json --reprove-timeout-ms 2500
commscheduler check-workload routed.json --format schedule -o routed-schedule.json
commscheduler export-padded routed-schedule.json -o runtime-bundle.json
```

`--routing joint` searches the shared topology for both routes and operation rounds for each collective request. Each transfer or sum reads values present at the start of its round. Releases, deadlines, directed capacities, shared capacity groups, and the optional local reduction budget still apply.

In the directed diamond example, each independently routed broadcast prefers the same lower-cost relay. The two fixed routes need three rounds. Joint synthesis uses both relays and finishes in two rounds. The witness records joint routing so `check-workload --reprove-timeout-ms` can search over routes again. A model, work, or timeout limit ends the search with an unproved minimum. In Python, use `WorkloadRequest`, `compile_joint_workload`, and `read_joint_workload`.

### Reserve an existing schedule

```sh
commscheduler plan-workload examples/workload-reserved-egress.json --routing joint \
  --max-rounds 2 -o reserved.json
commscheduler check-workload reserved.json --reprove-timeout-ms 2500
```

Add a job with a `plan` and `placements` to keep an existing schedule in the workload. Placements are zero-based absolute rounds in the source Plan's round and operation order. The reserved transfers and sums consume the same capacity as the newly synthesized jobs. The example preserves a checkpoint transfer on the first relay and routes a broadcast through the second relay to meet its deadline. The witness saves the reserved job names, Plans, and placements for a fresh proof. Use `WorkloadReservation(job, placements)` from Python.
