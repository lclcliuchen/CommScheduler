# Licensed under the MIT License.

"""Versioned JSON documents and human-readable schedule projections."""

import csv
import json
from collections import Counter
from dataclasses import asdict
from functools import lru_cache
from io import StringIO

from .model import (
    CapacityGroup,
    CustomRequest,
    Link,
    Plan,
    Reduce,
    Request,
    Slot,
    Topology,
    Transfer,
)

TOPOLOGY_FORMAT = "commscheduler.topology/v2"
PLAN_FORMAT = "commscheduler.schedule/v2"
COLLECTIVE_FORMAT = "commscheduler.collective/v2"


@lru_cache(maxsize=128)
def _record_schema(required, optional):
    return frozenset(required), frozenset(optional)


def _record(value, name, required, optional=()):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    try:
        required_fields, optional_fields = _record_schema(required, optional)
    except TypeError:
        required_fields, optional_fields = frozenset(required), frozenset(optional)
    keys = value.keys()
    if not optional_fields and keys == required_fields:
        return value
    missing = required_fields - keys
    unknown = keys - required_fields - optional_fields
    if missing or unknown:
        raise ValueError(
            f"invalid {name} fields: missing {sorted(missing)}, unknown {sorted(unknown)}"
        )
    return value


def _array(value, name):
    if not isinstance(value, list):
        raise ValueError(f"{name} must be an array")
    return value


def _local_asset_parts(asset, suffix, label):
    if (
        not isinstance(asset, str)
        or not asset.isprintable()
        or not asset.endswith(suffix)
        or ":" in asset
        or "\\" in asset
        or any(part in {"", ".", ".."} for part in asset.split("/"))
    ):
        raise ValueError(f"{label} must be a relative local {suffix} path")
    return tuple(asset.split("/"))


def _read_local_file(path, maximum, label):
    if not path.is_file():
        raise ValueError(f"{label} must be a regular local file: {path.name}")
    with path.open("rb") as stream:
        data = stream.read(maximum + 1)
    if len(data) > maximum:
        raise ValueError(f"{label} exceeds its size limit: {path.name}")
    return data


def _decode_unique_json(data, label):
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{label} JSON repeats key {key!r}")
            result[key] = value
        return result

    return json.loads(data.decode("utf-8"), object_pairs_hook=unique_object)


def topology_document(topology):
    document = {
        "format": TOPOLOGY_FORMAT,
        "ranks": topology.ranks,
        "links": [asdict(link) for link in topology.links],
    }
    if topology.capacity_groups:
        document["capacity_groups"] = [
            {
                "name": group.name,
                "capacity": group.capacity,
                "links": [list(edge) for edge in group.links],
            }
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
        edges = tuple(
            _array(link, "capacity group link")
            for link in _array(group["links"], "capacity group links")
        )
        groups.append(CapacityGroup(group["name"], group["capacity"], edges))
    return Topology(
        obj["ranks"],
        tuple(
            Link(**_record(link, "link", ("source", "target"), ("capacity", "cost")))
            for link in links
        ),
        tuple(groups),
    )


def _slot_document(slot):
    return [slot.rank, slot.index]


@lru_cache(maxsize=65536)
def _cached_slot(rank, index):
    return Slot(rank, index)


def _read_slot(value):
    if not isinstance(value, list):
        raise ValueError("slot must be an array")
    if len(value) != 2:
        raise ValueError("a slot must contain its rank and index")
    rank, index = value
    if type(rank) is int and type(index) is int:
        return _cached_slot(rank, index)
    return Slot(rank, index)


def custom_collective_document(request):
    return {
        "format": COLLECTIVE_FORMAT,
        "input_counts": list(request.input_counts),
        "output_sources": [
            [[_slot_document(origin) for origin in output] for output in row]
            for row in request.output_sources
        ],
    }


def read_custom_collective(value):
    obj = _record(
        value, "custom collective", ("format", "input_counts", "output_sources")
    )
    if obj["format"] != COLLECTIVE_FORMAT:
        raise ValueError(f"expected custom collective format {COLLECTIVE_FORMAT}")
    counts = _array(obj["input_counts"], "custom collective input counts")
    outputs = tuple(
        tuple(
            tuple(
                _read_slot(origin)
                for origin in _array(output, "custom collective output sources")
            )
            for output in _array(row, "custom collective rank output row")
        )
        for row in _array(obj["output_sources"], "custom collective rank outputs")
    )
    return CustomRequest(tuple(counts), outputs)


def _operation_document(op):
    target = _slot_document(op.target)
    if isinstance(op, Transfer):
        return {
            "kind": "transfer",
            "source": _slot_document(op.source),
            "target": target,
        }
    return {
        "kind": "reduce",
        "sources": [_slot_document(src) for src in op.sources],
        "target": target,
    }


def _read_operation(value):
    if not isinstance(value, dict):
        raise ValueError("operation must be an object")
    kind = value.get("kind")
    if kind == "transfer":
        if len(value) != 3 or "source" not in value or "target" not in value:
            _record(value, "transfer", ("kind", "target", "source"))
        pair = value["source"]
        if not isinstance(pair, list):
            raise ValueError("slot must be an array")
        if len(pair) != 2:
            raise ValueError("a slot must contain its rank and index")
        source_rank, source_index = pair
        source = (
            _cached_slot(source_rank, source_index)
            if type(source_rank) is int and type(source_index) is int
            else Slot(source_rank, source_index)
        )
        pair = value["target"]
        if not isinstance(pair, list):
            raise ValueError("slot must be an array")
        if len(pair) != 2:
            raise ValueError("a slot must contain its rank and index")
        target_rank, target_index = pair
        target = (
            _cached_slot(target_rank, target_index)
            if type(target_rank) is int and type(target_index) is int
            else Slot(target_rank, target_index)
        )
        return Transfer(source, target)
    if kind == "reduce":
        if len(value) != 3 or "sources" not in value or "target" not in value:
            _record(value, "reduce", ("kind", "target", "sources"))
        raw_sources = value["sources"]
        if not isinstance(raw_sources, list):
            raise ValueError("reduction sources must be an array")
        sources = []
        append = sources.append
        for pair in raw_sources:
            if not isinstance(pair, list):
                raise ValueError("slot must be an array")
            if len(pair) != 2:
                raise ValueError("a slot must contain its rank and index")
            rank, index = pair
            append(
                _cached_slot(rank, index)
                if type(rank) is int and type(index) is int
                else Slot(rank, index)
            )
        pair = value["target"]
        if not isinstance(pair, list):
            raise ValueError("slot must be an array")
        if len(pair) != 2:
            raise ValueError("a slot must contain its rank and index")
        rank, index = pair
        target = (
            _cached_slot(rank, index)
            if type(rank) is int and type(index) is int
            else Slot(rank, index)
        )
        return Reduce(tuple(sources), target)
    op = _record(value, "operation", ("kind", "target"), ("source", "sources"))
    raise ValueError(f"unknown operation kind {op['kind']!r}")


def _request_document(request):
    if isinstance(request, CustomRequest):
        return {"collective": "custom", "spec": custom_collective_document(request)}
    result = {"collective": request.collective.value, "chunks": request.chunks}
    if request.root is not None:
        result["root"] = request.root
    return result


def _read_request(value):
    if isinstance(value, dict) and value.get("collective") == "custom":
        record = _record(value, "custom schedule request", ("collective", "spec"))
        return read_custom_collective(record["spec"])
    return Request(**_record(value, "request", ("collective", "chunks"), ("root",)))


def plan_document(plan):
    return {
        "format": PLAN_FORMAT,
        "topology": topology_document(plan.topology),
        "request": _request_document(plan.request),
        "rounds": [
            [_operation_document(op) for op in operations] for operations in plan.rounds
        ],
        "outputs": [list(row) for row in plan.outputs],
    }


def read_plan(value):
    obj = _record(value, "plan", ("format", "topology", "request", "rounds", "outputs"))
    if obj["format"] != PLAN_FORMAT:
        raise ValueError(f"expected schedule format {PLAN_FORMAT}")
    topology = read_topology(obj["topology"])
    request = _read_request(obj["request"])
    rounds = tuple(
        tuple(map(_read_operation, _array(row, "round")))
        for row in _array(obj["rounds"], "rounds")
    )
    outputs = tuple(
        tuple(_array(row, "rank outputs")) for row in _array(obj["outputs"], "outputs")
    )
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
            writer.writerow(
                (
                    index,
                    "transfer" if transfer else "reduce",
                    addresses,
                    op.target.rank,
                    op.target.index,
                )
            )
    return stream.getvalue()


def export_dot(plan):
    traffic = Counter(
        (op.source.rank, op.target.rank)
        for operations in plan.rounds
        for op in operations
        if isinstance(op, Transfer)
    )
    lines = ["digraph schedule {"]
    lines.extend(
        f'  r{rank} [label="rank {rank}"];' for rank in range(plan.topology.ranks)
    )
    lines.extend(
        f'  r{link.source} -> r{link.target} [label="{traffic[link.source, link.target]} transfers / capacity {link.capacity}"];'
        for link in plan.topology.links
    )
    return "\n".join((*lines, "}", ""))
