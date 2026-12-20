# Collective layouts and authored schedules

Use a built-in layout, declare custom contributors, or specify each named transfer and sum. Run these commands from the repository root.

## Inspect link capacity

```sh
commscheduler plan allgather --chunks 2 --topology examples/ring-shared-topology.json -o gathered.json
commscheduler check gathered.json --capacity-report
```

The extra `capacity` object lists directed links in source and target order
and groups by name. Each entry counts transfers, the peak load in a single
round, the first zero-based round at that peak and the number of rounds that
used every slot. Unused resources have zero counts and a null first peak.
One transfer can use several shared groups, so sum link totals to recover the
plan's transfer count. Measure hardware timing separately.

Python callers can use `stats, capacity = commscheduler.validate_with_capacity(plan)`.
The interpreter accumulates counts during validation without storing a
link-by-round matrix.

## Compare two schedules

Use `compare-plans` to validate two schedules and compare their topology,
request, outputs, round count and resource summary. The `identical` flag is
true only when the topology, request, outputs and complete round operations
match. `rounds.changed` counts differing shared round positions and
`rounds.first_difference` is the first differing zero-based round.

```sh
commscheduler compare-plans baseline.json candidate.json
```

In Python call `commscheduler.compare_plans(baseline, candidate)` with loaded
`Plan` objects.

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
commscheduler topology complete --ranks 3 -o topology.json
commscheduler plan scan --topology topology.json -o prefix.json
printf '%s\n' '[[2], [5], [-1]]' | commscheduler replay prefix.json --inputs -
```

The outputs are `[[2], [7], [6]]`. The compiler encodes these collectives as
provenance requests. Both the plan and frontier commands use the same contracts.
`stock_request(kind, ranks, chunks, root=...)` and `roots=[...]` build these
contracts in Python. The Simple runtime XML exporter accepts contracts with
uniform input and output layouts, subject to its legacy buffer limits.

## Define a custom collective

When output shapes or ownership vary by rank, use a `commscheduler.collective/v2` document. Set `input_counts` to the number of initial slots at each rank. In `output_sources`, provide one row per rank and a list of input slots for every desired output. Each slot is a zero-based `[rank, index]` pair. An output copies one input or sums several distinct inputs. Individual ranks can have empty input or output rows.

```sh
cat > collective.json <<'JSON'
{
  "format": "commscheduler.collective/v2",
  "input_counts": [1, 1, 0],
  "output_sources": [[], [], [[[0, 0], [1, 0]], [[1, 0]]]]
}
JSON
commscheduler topology line --ranks 3 -o topology.json
commscheduler plan-custom collective.json --topology topology.json --routing compare -o schedule.json
commscheduler check schedule.json
printf '%s\n' '[[4], [6], []]' | commscheduler replay schedule.json --inputs -
```

The result is `[[], [], [10, 6]]`. The planner reuses previously delivered inputs across outputs and performs sums at the destination. Only requested input-to-output paths need to be reachable. The schedule embeds the specification so the checker can verify output order and provenance separately from the numerical values. The specification describes copies and sums of original input slots, with no executable callbacks or runtime-specific launch instructions.

In Python, pass a `CustomRequest(input_counts, output_sources)` and use `Slot(rank, index)` for each source. `compile_plan`, `validate`, and `replay_plan` use the same entry points as the built-in collectives.


## Author a schedule

Use an `commscheduler.program/v2` document when you want to choose the transfers and reduction tree. The [three-rank ring program](../examples/ring-program.json) reduces three chunks in two hops each, then distributes the sums in two more hops. Its [directed topology](../examples/ring-shared-topology.json) limits each link to one chunk and the shared fabric to two chunks per round.

```sh
commscheduler compile examples/ring-program.json --topology examples/ring-shared-topology.json -o ring.json
commscheduler check ring.json
printf '%s\n' '[[2, 13, 41], [3, 17, 43], [5, 19, 47]]' | commscheduler replay ring.json --inputs -
commscheduler compile examples/ring-program.json --topology examples/ring-shared-topology.json \
  --format commscheduler-xml -o ring.xml
```

The plan has six rounds, twelve transfers, six local sums, and a shared fabric peak of two chunks per round. Every rank gets `[10, 49, 131]`. Each CPU input scalar represents one chunk.

- `tensors` declare a name, a numeric `dtype`, a shape, and a partition into equal contiguous chunks. All input chunks in a program share a dtype and element count. The named declarations guide compilation. The runtime caller supplies the corresponding buffer layout and datatype.
- `inputs` name initial values by rank, tensor, and zero-based chunk index. Their order at each rank is the input-slot order of the collective request.
- A `send` reads a named value and produces a fresh name on the target rank across one directed link. A `sum` takes two or more names on one rank. All operands must refer to the same logical tensor chunk and contain disjoint original contributions.
- `outputs` list the requested value names at each rank in collective output order. The standard plan verifier checks the result against the built-in request or embedded custom specification.

Operations can reference values declared later. Operand reads imply a dependency, and `after` adds dependencies on other named operations. Each dependency crosses a round boundary. A zero-based `round` fixes an operation in place. A `deadline` sets the latest inclusive round. Both schedulers enforce dependencies, link capacities, shared capacity, pins, and deadlines. Specify rounds and deadlines below 100,000. The default greedy scheduler places ready operations at the earliest permitted round, prioritizing tighter deadlines and using declaration order for ties.

```sh
python -m pip install '.[exact]'
commscheduler compile examples/ring-program.json --topology examples/ring-shared-topology.json \
  --scheduling exact --max-rounds 12 --timeout-ms 10000 -o ring-exact.json
```

The optional exact scheduler finds the minimum round count for the supplied operations and paths. It uses a bounded, single-thread solver and validates the resulting schedule. A timeout reports the search outcome without claiming a minimum. The Python API exposes the same options on `compile_program`.

Rounds and `after` constraints shape the offline plan. XML lowering preserves data dependencies and ordered peer traffic. Cross-rank synchronization for custom barriers or control-only dependencies requires a runtime interface outside this exporter.

The Python API provides `TensorSpec`, `InputValue`, `Send`, `Sum`, and `ScheduleProgram`. Use `read_program(document)` to read decoded JSON, `program_document(program)` to serialize it, and `compile_program(topology, program)` to obtain a checked `Plan`.

## Check fabric capacity and output layout

Run `PYTHONPATH=tests python -m unittest test_capacity_vectors` from the
checkout with the package installed. Each line of
`tests/capacity_vectors.jsonl` describes one complete request, including
directed links in source, target, capacity, cost order. A failing subtest
reports the case ID. Use that ID to locate the entire input on one line.

The suite covers a single rank and eight connected fabrics, each with six
resource configurations and five collective operations. Distinct integer
inputs identify source ranks and chunk positions. The test builds expected
outputs from those inputs and separately counts transfers per round from the
compiled operations. A transfer consumes one slot on its link and one on
each covering group. The checks include idle links, the first round at peak
load and the number of rounds at capacity.
