# Plan a collective for alternative fabrics

[Guide index](../README.md) · [Topology formats](topology.md) · [Routing and proofs](synthesis.md)

Use one portable schedule when a collective must run on any of several known
fabrics. Each variant needs the same communicator rank order. A reusable
schedule uses only directed links that exist in every variant. For each
common link, the planner uses the smallest declared capacity. It applies all
original shared-group limits to the remaining links. The largest per-link
routing cost guides the heuristic on the resulting topology.

## Choose one schedule for both fabrics

The example scatters four distinct values from rank 0 to two receivers. In
the normal fabric the two direct links can send the scatter in one round.
During maintenance their shared uplink can carry one transfer per round.
The common plan completes in four rounds and keeps the same input offsets
for each recipient on both fabrics.

```sh
python examples/plan_for_fabric_variants.py > variant-demo.json
python - <<'PY'
import json
from pathlib import Path

demo = json.loads(Path("variant-demo.json").read_text())
documents = {**demo["topologies"], "scatter": demo["request"], "inputs": demo["inputs"]}
for name, document in documents.items():
    Path(f"{name}.json").write_text(json.dumps(document) + "\n")
PY
commscheduler plan-variants --variant normal normal.json --variant maintenance maintenance.json \
  --spec scatter.json -o common.json
commscheduler replay common.json --inputs inputs.json
```

Use `--collective`, `--chunks` and any required root options to plan a built-in
collective. With Python, pass a name-to-`Topology` mapping and a request to
`commscheduler.robust.plan_for_variants`.

## Check the original capacity limits

Check a saved schedule on the actual variant topology documents. The output
includes statistics for each variant and its original shared-group names.
Use the inspection output to find variants that exclude a link and the
declared groups that determine each common shared limit.

```sh
commscheduler check-variants common.json --variant normal normal.json --variant maintenance maintenance.json
commscheduler inspect-variants --variant normal normal.json --variant maintenance maintenance.json
commscheduler intersect-topologies --variant normal normal.json --variant maintenance maintenance.json \
  -o common-topology.json
```

The maintenance fabric rejects the one-round schedule because it exceeds
`shared-uplink`. The common schedule attains that group's limit in each
round. Each fabric can also have a valid schedule while their common
topology lacks a required path.

## Prove the common round bound

The bound report contains a certificate for the common topology and one
for each individual fabric. In this example the cut separating rank 0
from both receivers requires four independent values. Its shared limit
gives a four-round lower bound for the common fabric. The solver can
construct a schedule at this bound with `.[exact]` installed.

```sh
commscheduler bounds-variants --variant normal normal.json --variant maintenance maintenance.json \
  --spec scatter.json
commscheduler plan-variants --variant normal normal.json --variant maintenance maintenance.json \
  --spec scatter.json --routing exact --max-rounds 4 -o optimal.json
```

## Compare modeled duration across fabrics

Provide a [performance profile](synthesis.md#estimate-a-schedule-at-the-calls-message-size)
for each fabric when the same schedule will run under different link and
shared-resource rates. `estimate-variant-cost` reports the duration on each
fabric and its maximum. `select-variant-plan` compares saved schedules and
chooses the smallest of those maxima. Its report includes incompatible
candidates and the reasons they were excluded.

```sh
python examples/choose_a_common_broadcast_route.py --directory timing-example
commscheduler estimate-variant-cost timing-example/draft.json \
  --variant normal timing-example/normal.json --variant maintenance timing-example/maintenance.json \
  --count 2 --element-bytes 4
commscheduler select-variant-plan timing-example/draft.json timing-example/optimal.json \
  --variant normal timing-example/normal.json --variant maintenance timing-example/maintenance.json \
  --count 2 --element-bytes 4 --format schedule -o selected.json
```

`propose-variant-plans` builds a candidate using the common topology and
additional candidates guided by the individual profiles. All candidates
use common directed links and are checked on the original fabrics. Use its
report to see which profiles generated each distinct route. Install
`.[exact]` and use `solve-variant-cost` to search schedules within a fixed
round horizon and budget. The solver compares total duration per fabric
using the same schedule and call size across all profiles.

```sh
commscheduler propose-variant-plans --collective broadcast --root 0 \
  --variant normal timing-example/normal.json --variant maintenance timing-example/maintenance.json \
  --count 2 --element-bytes 4 -o candidates.json
commscheduler solve-variant-cost --collective broadcast --root 0 --chunks 1 2 \
  --variant normal timing-example/normal.json --variant maintenance timing-example/maintenance.json \
  --count 2 --element-bytes 4 --max-rounds 2 --timeout-ms 4000 -o proof.json
```

The sample's two profile-guided candidates have a worst-fabric estimate of
116 ns. The exact plan sends the last hop through a third relay and proves
a 46 ns bound on both fabrics. The example checks both scalars and their
original offsets at all five recipients through CPU replay of its XML.

The search report records one proof for each available chunk layout and
preserves the verified plan when the available time or model budget limits
the proof. For a single chunk layout, `--initial-plan` supplies a saved
schedule to check as an initial upper bound. `--format schedule` requires a
proved optimum. Duration estimates depend on the supplied profile. Measure
the complete hardware execution on the intended communicator.
