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
msccl plan-variants --variant normal normal.json --variant maintenance maintenance.json \
  --spec scatter.json -o common.json
msccl replay common.json --inputs inputs.json
```

Use `--collective`, `--chunks` and any required root options to plan a built-in
collective. With Python, pass a name-to-`Topology` mapping and a request to
`msccl.robust.plan_for_variants`.

## Check the original capacity limits

Check a saved schedule on the actual variant topology documents. The output
includes statistics for each variant and its original shared-group names.
Use the inspection output to find variants that exclude a link and the
declared groups that determine each common shared limit.

```sh
msccl check-variants common.json --variant normal normal.json --variant maintenance maintenance.json
msccl inspect-variants --variant normal normal.json --variant maintenance maintenance.json
msccl intersect-topologies --variant normal normal.json --variant maintenance maintenance.json \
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
msccl bounds-variants --variant normal normal.json --variant maintenance maintenance.json \
  --spec scatter.json
msccl plan-variants --variant normal normal.json --variant maintenance maintenance.json \
  --spec scatter.json --routing exact --max-rounds 4 -o optimal.json
```
