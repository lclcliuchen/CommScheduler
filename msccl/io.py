# Licensed under the MIT License.

"""Versioned JSON documents and human-readable schedule projections."""

import csv
from collections import Counter
from dataclasses import asdict
from io import StringIO

from .model import CapacityGroup, Link, Plan, Reduce, Request, Slot, Topology, Transfer

TOPOLOGY_FORMAT = "msccl.topology/v2"
PLAN_FORMAT = "msccl.schedule/v2"


def _record(value, name, required, optional=()):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    missing = set(required) - value.keys()
    unknown = value.keys() - set(required) - set(optional)
    if missing or unknown:
        raise ValueError(f"invalid {name} fields: missing {sorted(missing)}, unknown {sorted(unknown)}")
    return value


def _array(value, name):
    if not isinstance(value, list):
        raise ValueError(f"{name} must be an array")
    return value


def topology_document(topology):
    document = {"format": TOPOLOGY_FORMAT, "ranks": topology.ranks, "links": [asdict(link) for link in topology.links]}
    if topology.capacity_groups:
        document["capacity_groups"] = [
            {"name": group.name, "capacity": group.capacity, "links": [list(edge) for edge in group.links]}
            for group in topology.capacity_groups
        ]
    return document


def read_topology(value):
    obj = _record(value, "topology", ("format", "ranks", "links"), ("capacity_groups",))
    if obj["format"] != TOPOLOGY_FORMAT:
        raise ValueError(f"expected topology format {TOPOLOGY_FORMAT}")
    links = _array(obj["links"], "topology links")
    groups = []
    for entry in _array(obj.get("capacity_groups", []), "topology capacity groups"):
        group = _record(entry, "capacity group", ("name", "capacity", "links"))
        edges = tuple(_array(link, "capacity group link") for link in _array(group["links"], "capacity group links"))
        groups.append(CapacityGroup(group["name"], group["capacity"], edges))
    return Topology(
        obj["ranks"],
        tuple(Link(**_record(link, "link", ("source", "target"), ("capacity", "cost"))) for link in links),
        tuple(groups),
    )


def _slot_document(slot):
    return [slot.rank, slot.index]


def _read_slot(value):
    pair = _array(value, "slot")
    if len(pair) != 2:
        raise ValueError("a slot must contain its rank and index")
    return Slot(*pair)


def _operation_document(op):
    target = _slot_document(op.target)
    if isinstance(op, Transfer):
        return {"kind": "transfer", "source": _slot_document(op.source), "target": target}
    return {"kind": "reduce", "sources": [_slot_document(src) for src in op.sources], "target": target}


def _read_operation(value):
    op = _record(value, "operation", ("kind", "target"), ("source", "sources"))
    if op["kind"] == "transfer":
        _record(op, "transfer", ("kind", "target", "source"))
        return Transfer(_read_slot(op["source"]), _read_slot(op["target"]))
    if op["kind"] == "reduce":
        _record(op, "reduce", ("kind", "target", "sources"))
        sources = tuple(_read_slot(src) for src in _array(op["sources"], "reduction sources"))
        return Reduce(sources, _read_slot(op["target"]))
    raise ValueError(f"unknown operation kind {op['kind']!r}")


def plan_document(plan):
    request = {"collective": plan.request.collective.value, "chunks": plan.request.chunks}
    if plan.request.root is not None:
        request["root"] = plan.request.root
    return {
        "format": PLAN_FORMAT,
        "topology": topology_document(plan.topology),
        "request": request,
        "rounds": [[_operation_document(op) for op in operations] for operations in plan.rounds],
        "outputs": [list(row) for row in plan.outputs],
    }


def read_plan(value):
    obj = _record(value, "plan", ("format", "topology", "request", "rounds", "outputs"))
    if obj["format"] != PLAN_FORMAT:
        raise ValueError(f"expected schedule format {PLAN_FORMAT}")
    topology = read_topology(obj["topology"])
    request = Request(**_record(obj["request"], "request", ("collective", "chunks"), ("root",)))
    rounds = tuple(tuple(_read_operation(op) for op in _array(row, "round")) for row in _array(obj["rounds"], "rounds"))
    outputs = tuple(tuple(_array(row, "rank outputs")) for row in _array(obj["outputs"], "outputs"))
    return Plan(topology, request, rounds, outputs)


def export_csv(plan):
    stream = StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(("round", "kind", "sources", "target_rank", "target_slot"))
    for index, operations in enumerate(plan.rounds):
        for op in operations:
            transfer = isinstance(op, Transfer)
            sources = (op.source,) if transfer else op.sources
            addresses = " ".join(f"{src.rank}:{src.index}" for src in sources)
            writer.writerow((index, "transfer" if transfer else "reduce", addresses, op.target.rank, op.target.index))
    return stream.getvalue()


def export_dot(plan):
    traffic = Counter(
        (op.source.rank, op.target.rank)
        for operations in plan.rounds for op in operations if isinstance(op, Transfer)
    )
    lines = ["digraph schedule {"]
    lines.extend(f'  r{rank} [label="rank {rank}"];' for rank in range(plan.topology.ranks))
    lines.extend(
        f'  r{link.source} -> r{link.target} [label="{traffic[link.source, link.target]} transfers / capacity {link.capacity}"];'
        for link in plan.topology.links
    )
    return "\n".join((*lines, "}", ""))
