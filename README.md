# MSCCL Planner

MSCCL Planner compiles collective communication schedules for directed network topologies. You can inspect which links carry each chunk, verify the result symbolically, and run small numerical examples entirely on a CPU. It requires Python 3.11 or later and uses the standard library at runtime.

## Build and check a plan

```sh
python -m pip install .
msccl topology ring --ranks 3 --capacity 1 -o topology.json
msccl plan allreduce --topology topology.json --chunks 2 -o schedule.json
msccl check schedule.json
printf '%s\n' '[[1, 10], [2, 20], [3, 30]]' > inputs.json
msccl simulate schedule.json --inputs inputs.json
msccl export schedule.json --format csv -o trace.csv
msccl export schedule.json --format dot -o links.dot
```

The simulation returns `[[6, 60], [6, 60], [6, 60]]`. The check reports round counts, transfers, local reductions, peak link load, and storage slots per rank. Output defaults to standard output. Use `python -m msccl` to run directly from a source checkout.

## Topology and operation formats

Topology documents declare `msccl.topology/v2`. Each directed link has a positive `capacity` in chunks per round and a positive `cost` for route selection. The directed ring, bidirectional line, and complete graph are built in. [Weighted topology example](examples/weighted-topology.json)

Plans use `msccl.schedule/v2`. A plan embeds its topology and collective request, lists the operations in each round, and lists result slots by rank. Operations read values available at the start of a round and publish new slots at the end. The compiler uses minimum-cost paths for exchanges and directed distribution and reduction trees for the other collectives. Edge capacity constrains scheduling directly. Reported rounds describe this abstract execution model.

The verifier independently propagates the identity and multiplicity of each input chunk through the schedule. Every output must have exactly the collective's expected provenance. It checks missing links, link capacity, reads before writes, and attempts to overwrite slots before exposing results.

## Collectives and chunk order

| Collective | Inputs per rank | Outputs per rank |
| --- | --- | --- |
| `allgather` | N chunks | N per source rank, in source order |
| `allreduce` | N chunks | N sums across ranks |
| `alltoall` | N per destination, in destination order | N per source, in source order |
| `broadcast` | N at `--root`, empty elsewhere | N chunks from the root |
| `reduce-scatter` | N per owner, in owner order | N sums owned by this rank |

N is the value of `--chunks`. The numerical simulator uses finite integer or floating-point values. The order of floating-point additions follows the generated reduction tree.

## Python and verification

```python
from msccl import Request, Topology, compile_plan, simulate, validate

plan = compile_plan(Topology.preset("line", 3), Request("allgather", 1))
assert validate(plan).ranks == 3
assert simulate(plan, [[1], [2], [3]]) == ((1, 2, 3),) * 3
```

Run `python -m unittest discover -s tests -v` for the offline suite.

## Migration

The pre-v2 Git archive preserves the MSCCLang DSL, Z3 solver commands, legacy JSON/XML formats, registered machine plans, and NCCL launcher. The v2 command produces portable schedules for planning, inspection, and CPU simulation. CSV and DOT are inspection exports. Hardware launch and runtime XML remain v1 workflows.

The original MSCCL Tools project was created by [Microsoft and its contributors](https://github.com/microsoft/msccl-tools). This repository remains distributed under the [MIT license](LICENSE).
