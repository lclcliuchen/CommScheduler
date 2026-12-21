# Topology, rank placement, and repair

Describe the available links and their shared resources before planning. Run commands from the repository root after [installing the planner](../README.md#build-and-check-a-plan).

## Topology and operation formats

Topology documents declare `commscheduler.topology/v2`. Each directed link has a positive `capacity` in chunks per round and a positive `cost` for route selection. The directed ring, bidirectional line, and complete graph are built in. [Weighted topology example](../examples/weighted-topology.json)

Use `inspect-topology` to summarize a topology document without compiling a plan. It reports rank and link counts, total link capacity, capacity and cost distributions, per-rank in and out degree, isolated ranks, and capacity groups.

```sh
commscheduler inspect-topology examples/weighted-topology.json
```

To model links that share a switch, NIC, or half-duplex connection, add an optional `capacity_groups` array to the topology document. Each entry has a unique `name`, a positive integer `capacity` in chunks per round, and a list of existing directed `links` as `[source, target]` pairs. For example, this group limits the aggregate traffic in both directions between ranks 0 and 1 to one chunk per round.

```json
{
  "capacity_groups": [
    {"name": "half-duplex", "capacity": 1, "links": [[0, 1], [1, 0]]}
  ]
}
```

A transfer uses one unit of capacity on its link and one unit in every group that contains that link. The compiler schedules transfers against all applicable limits while retaining minimum-cost routes. The verifier checks each limit independently, and `commscheduler check` reports a `capacity_group_peaks` object with the highest observed load for every configured group.

Plans use `commscheduler.schedule/v2`. A plan embeds its topology and collective request, lists the operations in each round, and lists result slots by rank. Operations read values available at the start of a round and publish new slots at the end. The compiler uses minimum-cost paths for exchanges and directed distribution and reduction trees for the other collectives. Edge capacity constrains scheduling directly. Reported rounds describe this abstract execution model.

The verifier independently propagates the identity and multiplicity of each input chunk through the schedule. Every output must have exactly the collective's expected provenance. It checks missing links, link capacity, reads before writes, and attempts to overwrite slots before exposing results.

### Import an NVIDIA topology capture

```sh
nvidia-smi topo -m > gpu-topology.txt
commscheduler import-topology gpu-topology.txt -o topology.json
```

The importer reads a saved capture or standard input with `commscheduler import-topology -`. Planner ranks follow the GPU column order, so a header starting with `GPU2 GPU0` assigns rank 0 to `GPU2` and rank 1 to `GPU0`. The Python function `parse_nvidia_smi_topology(text)` returns the graph, the mapping in `gpu_labels`, and reported CPU and NUMA affinities for each rank. The link graph uses the GPU matrix cells. [NVIDIA topology and affinity fields](https://docs.nvidia.com/deploy/nvidia-smi/index.html#topology)

Pass the ordered GPU labels used by the application when they differ from the
capture header. Only directed links between selected GPUs enter the graph.
The Python APIs are `ImportedNvidiaTopology.select_devices(labels)` for
captured GPU labels and `select_topology_ranks(topology, ordered_ranks)` for
arbitrary previously numbered topologies.

```sh
commscheduler import-topology examples/fabric-two-hosts/right.txt --devices GPU1 GPU7 -o visible-topology.json
```

Each `NVn` cell maps to capacity `n` and cost 1. PCIe and system paths use capacity 1, with costs 2 through 6 for `PIX`, `PXB`, `PHB`, `NODE`, and `SYS`, respectively. These model weights support offline planning. Configure shared capacity groups explicitly and use hardware measurements for bandwidth and peer-access evaluation. [NVIDIA topology command reference](https://docs.nvidia.com/deploy/nvidia-smi/index.html#topology)

Use `--format ranks` to inspect GPU labels, CPU affinity, memory NUMA
affinity, and GPU NUMA IDs in the selected communicator order.
`--gpu-inventory` adds the GPU UUID and normalized PCI bus address.
Capture the inventory and topology under the same NVIDIA enumeration
so each index refers to the same device. [NVIDIA device identifiers](https://docs.nvidia.com/deploy/nvidia-smi/index.html#id-id)

```sh
nvidia-smi --query-gpu=index,uuid,pci.bus_id --format=csv,noheader > gpu-inventory.csv
commscheduler import-topology gpu-topology.txt --gpu-inventory gpu-inventory.csv --format ranks
```

`--format hierarchy` groups the selected devices by their reported memory
NUMA nodes. Within a group the default leader minimizes the sum of directed
routing costs to and from its members. You can override a group's leader
with `--leader GPU`. Python callers can pass the saved capture to
`parse_nvidia_smi_topology` and then call `numa_rank_groups`.

```sh
commscheduler import-topology examples/numa-dual-socket.txt --format ranks
commscheduler import-topology examples/numa-dual-socket.txt -o numa-topology.json
commscheduler import-topology examples/numa-dual-socket.txt --format hierarchy -o numa-hierarchy.json
commscheduler plan-hierarchical allreduce --topology numa-topology.json \
  --hierarchy numa-hierarchy.json --chunks 2 -o numa-allreduce.json
```

Use `--peer-access CAPTURE` to restrict links with a saved capability report
from `nvidia-smi topo -p2p`. The planner retains a pair when both directed
cells report `OK` in every supplied capture. It keeps each surviving link's
original cost and capacity. Python exposes `parse_nvidia_peer_access` and
`restrict_nvidia_peer_access` for the same workflow.
[NVIDIA peer capability command](https://docs.nvidia.com/deploy/nvidia-smi/index.html#topology) · [NVIDIA example status matrix](https://docs.nvidia.com/multi-node-nvlink-systems/mnnvl-user-guide/verifying.html)

```sh
nvidia-smi topo -m > gpu-topology.txt
nvidia-smi topo -p2p r > peer-reads.txt
nvidia-smi topo -p2p w > peer-writes.txt
commscheduler import-topology gpu-topology.txt --peer-access peer-reads.txt \
  --peer-access peer-writes.txt -o peer-topology.json
```

### Compose a fabric from saved GPU maps

Name each host and its leader device in an `commscheduler.fabric-layout/v2` document.
Use a local topology and ordered `devices`, or a `capture` reference to a
saved plain-text GPU matrix with its optional `sha256`. The layout resolves
each capture beside the manifest. Host order and GPU column order determine
the global ranks. [Two-host example](../examples/fabric-two-hosts/layout.json)

A capture reference can set `"devices": ["GPU1", "GPU7"]` to select those GPUs
in local rank order. A selected host must still include the devices named in
its leader, inter-host links, and shared capacity groups.

Set `"inventory": {"path": "gpu-inventory.csv"}` in a host's capture reference
to store stable GPU UUIDs in the composed rank map. Use the inventory and
topology from the same host and device enumeration. The CSV path is relative
to the manifest and accepts an optional `sha256`. The `devices` selection uses
the captured GPU indices. Leaders, inter-host links, and shared groups accept
either a captured GPU label or the canonical UUID from `import-topology
--format ranks`. Use UUIDs there when updating captures after an enumeration
change, so each named link still connects the same physical devices.
Run `python examples/move_plan_after_gpu_renumbering.py` to compare two example
captures in which GPU indices change from `7,4,1` to `0,3,6`. The stable rank
map moves an existing AllToAll to the new order and CPU replay verifies the
values and original input offsets. [Before](../examples/gpu-renumbering/before.json) · [After](../examples/gpu-renumbering/after.json)

Set `"peer_access": [{"path": "peer-reads.txt"}]` inside a host's capture
reference to apply saved capability reports to that host's local links.
Each report resolves beside the layout and accepts an optional `sha256`.
Capacity groups keep their original limits over surviving links. The
layout defines the inter-host links. [Executable peer-route example](../examples/route_around_peer_access.py)

```sh
commscheduler compose-fabric examples/fabric-two-hosts/layout.json --format topology -o fabric.json
commscheduler compose-fabric examples/fabric-two-hosts/layout.json --format hierarchy -o hosts.json
commscheduler compose-fabric examples/fabric-two-hosts/layout.json --format ranks
commscheduler plan-distributed-alltoall --topology fabric.json --hierarchy hosts.json --format witness -o exchange.json
commscheduler check-distributed exchange.json --format schedule -o exchange-plan.json
```

Specify each inter-host link with `[host, device]` endpoints. Each link has
its own directed capacity and cost. A shared capacity group may contain
fabric links and host-local links. The example has two and three GPUs on its
hosts, an asymmetric gateway pair, and one shared fabric slot per round.

The default `bundle` output carries the topology, hierarchy, and rank map
together. Python exposes `load_fabric_layout` and `read_fabric_layout`, with
`compose_fabric` for already loaded hosts. Use `read_composed_fabric` to
check that a resolved rank map and hierarchy still describe the same hosts.

Use `select-fabric` on a resolved bundle to extract a communicator after
device allocation. Repeat `--device HOST GPU` in global rank order. When you
omit a participating host's leader, use `--leader HOST GPU` to set a new one.
The selected topology retains existing links between selected devices
and the capacity limits on those links. The Python entry point is
`select_fabric_devices`.

```sh
commscheduler compose-fabric examples/fabric-two-hosts/layout.json -o complete-fabric.json
commscheduler select-fabric complete-fabric.json --device right-host GPU1 --device left-host GPU0 \
  --device right-host GPU7 --device left-host GPU2 -o visible-fabric.json
commscheduler plan-distributed-alltoall --fabric visible-fabric.json --format witness -o visible-exchange.json
```

Run `python examples/exchange_across_named_hosts.py` to verify the five-rank
example's CPU results and original input offsets through the exported XML.
It completes the exchange in 13 plan rounds at one chunk per shared group
per round.

### Replicate a local topology across hosts

```sh
commscheduler topology line --ranks 2 --capacity 2 -o host.json
commscheduler replicate-fabric host.json --hosts left right --remote-capacity 2 \
  --ingress-capacity 2 --egress-capacity 2 --devices GPU2 GPU0 --leader 1 -o repeated-fabric.json
```

Replication keeps each host's local link directions, weights, and capacity
groups. It connects all cross-host device pairs. `--ingress-capacity` and
`--egress-capacity` constrain the total transfers through each host's
corresponding shared port per round. `--leader` is a local rank and
`--devices` supplies the labels in local rank order. `--max-work-items`
bounds expansion of the dense cross-host fabric. Python exposes the same
workflow as `replicate_fabric`.

### Bind a performance profile to devices

A named timing profile identifies each directed link by its `[host, device]`
endpoints. Rates use bytes per second and startup uses nanoseconds. Use the
resolved names for shared capacity groups. Binding verifies that the profile
describes every directed link and shared group in the fabric.

```sh
commscheduler compose-fabric examples/fabric-two-hosts/layout.json -o named-fabric.json
commscheduler bind-fabric-profile named-fabric.json examples/fabric-two-hosts/performance.json -o profile.json
commscheduler estimate-cost exchange-plan.json --profile profile.json --count 1024 --element-bytes 4
```

Use the `exchange-plan.json` from the capture example. Reordering hosts
changes the rank IDs while leaving the named rates attached to their original
devices. The example's input profile gives a 57,228 ns estimate in either
rank order. Python exposes `read_fabric_performance_profile` and
`fabric_performance_profile_document`. [Executable profile example](../examples/cost_a_named_fabric.py)

When estimating a selected communicator, pass its full fabric as
`--from-fabric` to keep the profile rates for the surviving links and groups.
The binder verifies the full profile and checks that the target graph exactly
matches the selected source devices. It keeps the original rates for each
surviving group, including a group with fewer links. Python callers can use
`project_fabric_performance_profile`.

When a peer report removes links, specify both `--from-fabric` and
`--allow-removed-links` to use the existing rates on the surviving graph.
The binder verifies every surviving link's capacity and routing cost and
checks the remaining shared capacity groups.

```sh
commscheduler bind-fabric-profile visible-fabric.json examples/fabric-two-hosts/performance.json \
  --from-fabric complete-fabric.json -o visible-profile.json
commscheduler check-distributed visible-exchange.json --format schedule -o visible-plan.json
commscheduler estimate-cost visible-plan.json --profile visible-profile.json --count 1024 --element-bytes 4
```

### Move a verified plan to equivalent ranks

```sh
commscheduler match-topology examples/isomorphism-source-topology.json examples/isomorphism-target-topology.json
commscheduler plan allgather --topology examples/isomorphism-source-topology.json -o source.json
commscheduler transplant source.json examples/isomorphism-target-topology.json -o target.json
```

The mapping lists the target rank for each source rank in order. Matching
checks directed edges, their capacities and costs, and the full membership of
each shared capacity group. Search returns `incomplete` if it exhausts its
state budget. Supply a known mapping with `--mapping` to verify and use it
directly. Transplanting relabels stock collective layouts as well as operations
and checks the new plan's output provenance.

When you have both named fabric bundles, derive the mapping from their device
locations and check that it preserves the topology limits.

```sh
commscheduler migrate-fabric-plan source-plan.json source-fabric.json target-fabric.json -o target-plan.json
commscheduler migrate-fabric-plan source-plan.json source-fabric.json target-fabric.json \
  --format inputs --inputs source-inputs.json --elements-per-chunk 2 -o target-inputs.json
```

Use `--format mapping` to inspect both rank orders. Input packing reorders
AllToAll's destination segments and ReduceScatter's owner segments as well
as the rank arrays. In Python, `migrate_fabric_plan` returns a migration
with `restore_replay` to recover the source order and input offsets of
the destination's CPU results. The [reranked AllToAll example](../examples/rerank_fabric_exchange.py)
checks these buffers with smaller XML chunks and verifies all 50 original
input offsets.

### Repair a schedule after a topology change

```sh
commscheduler plan broadcast --root 0 --chunks 4 \
  --topology examples/replan-base-topology.json -o original.json
commscheduler replan original.json examples/replan-failed-topology.json -o repaired.json
commscheduler check repaired.json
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

Use `--preserve-rounds N` with `--exact-suffix` to retain a specific
number of executable original rounds. This lets the exact planner reconsider
earlier transfers when a shorter deadline matters. Use zero to search from
the initial input state. A count beyond the first conflict returns that
round and its offending edge. Both `replan` and `repair-fabric-plan` accept
this option. Python exposes `preserve_rounds` on both repair functions.

Use `--fit-prefix` with `--exact-suffix` and `--max-rounds` to choose the
longest retained prefix that meets the deadline and transfer limit. The
details include the first candidate length and each longer prefix proven
infeasible. All candidates share the same solver deadline. When a solver
limit prevents a proof, the command returns the search error. In Python, pass
`fit_prefix=True` with the same budgets.

Run `python examples/fit_repair_to_deadline.py` to check one-, two-, and
three-round deadlines. The repairs preserve zero, one, and two of the
original rounds respectively, and each restores the same output and input
offsets.

Use `repair-fabric-plan` when the replacement layout also renumbers devices.
It maps each original device to its destination rank before checking the
executable prefix. The `details` output includes the old-to-new rank mapping
and reports conflicts in destination ranks. Use `--format inputs` to pack
the original scalar buffers for the resulting plan.

```sh
commscheduler repair-fabric-plan source-plan.json source-fabric.json changed-fabric.json \
  --format details -o repaired-fabric.json
commscheduler repair-fabric-plan source-plan.json source-fabric.json changed-fabric.json \
  --format inputs --inputs source-inputs.json --elements-per-chunk 2 -o repaired-inputs.json
```

Python callers can use `repair_fabric_plan` and pass its plan and
`rank_mapping` to `FabricPlanMigration` to restore CPU results and their
input offsets to the original device order. The example estimates the repaired
schedule with the original named rates for surviving links. [Executable peer-repair example](../examples/repair_peer_exchange.py)

When a device leaves the communicator, designate its replacement in the
new fabric using `--replace-device OLD_HOST OLD_DEVICE NEW_HOST NEW_DEVICE`.
Supply one flag for each departed device. Each replacement must be a device
added to the new fabric. The caller supplies the original logical inputs in
source order, including any data previously assigned to a departed device.
Repacking gives those inputs to the replacement rank. The reported prefix
counts rounds of the original schedule that can execute on the new fabric.

```sh
commscheduler compose-fabric examples/fabric-spare/source-layout.json -o original-fabric.json
commscheduler compose-fabric examples/fabric-spare/spare-layout.json -o spare-fabric.json
commscheduler repair-fabric-plan examples/fabric-spare/original-plan.json original-fabric.json spare-fabric.json \
  --replace-device right GPU-retired right GPU-spare --exact-suffix --max-rounds 3 \
  --format details -o replacement-plan.json
```

`migrate-fabric-plan` accepts the same flag for a spare whose topology matches
the original after applying the checked rank mapping. Python accepts
`replacements` as pairs of source and destination `RankLocation` records on
both functions.

Run `python examples/replace_a_failed_gpu.py` to verify a replacement that
preserves the first broadcast round and delivers the missing chunks via a
relay. The legacy XML selector cannot identify a broadcast root. The example
exports the explicit single-root layout as `custom` and verifies all 16
values and source offsets through CPU replay.
