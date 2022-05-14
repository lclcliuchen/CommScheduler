# Licensed under the MIT License.

"""Read named fabric layouts and persist their resolved rank mappings."""

from .fabric_topology import (
    ComposedFabric,
    FabricCapacityGroup,
    FabricHost,
    FabricLink,
    RankLocation,
    compose_fabric,
)
from .hierarchy import HIERARCHY_FORMAT, _partition, read_hierarchy
from .io import _array, _record, read_topology, topology_document
from .model import _integer

FABRIC_LAYOUT_FORMAT = "msccl.fabric-layout/v2"
COMPOSED_FABRIC_FORMAT = "msccl.composed-fabric/v2"


def _location(value):
    endpoints = _array(value, "rank location")
    if len(endpoints) != 2:
        raise ValueError("rank location must contain a host and device label")
    return RankLocation(*endpoints)


def _host(value):
    entry = _record(value, "fabric host", ("name", "topology", "devices", "leader"))
    return FabricHost(
        entry["name"],
        read_topology(entry["topology"]),
        tuple(_array(entry["devices"], "fabric host devices")),
        entry["leader"],
    )


def _link(value):
    entry = _record(value, "fabric link", ("source", "target"), ("capacity", "cost"))
    return FabricLink(
        _location(entry["source"]),
        _location(entry["target"]),
        entry.get("capacity", 1),
        entry.get("cost", 1),
    )


def _group(value):
    entry = _record(value, "fabric capacity group", ("name", "capacity", "links"))
    edges = []
    for pair in _array(entry["links"], "fabric capacity group links"):
        endpoints = _array(pair, "fabric capacity group link")
        if len(endpoints) != 2:
            raise ValueError("fabric capacity group link must name two locations")
        edges.append(tuple(map(_location, endpoints)))
    return FabricCapacityGroup(entry["name"], entry["capacity"], tuple(edges))


def read_fabric_layout(value) -> ComposedFabric:
    """Resolve a decoded fabric layout to a flat graph and rank mapping."""
    document = _record(
        value, "fabric layout", ("format", "hosts"), ("links", "capacity_groups")
    )
    if document["format"] != FABRIC_LAYOUT_FORMAT:
        raise ValueError(f"expected fabric layout format {FABRIC_LAYOUT_FORMAT}")
    return compose_fabric(
        map(_host, _array(document["hosts"], "fabric hosts")),
        map(_link, _array(document.get("links", []), "fabric links")),
        map(
            _group,
            _array(document.get("capacity_groups", []), "fabric capacity groups"),
        ),
    )


def composed_fabric_document(fabric: ComposedFabric) -> dict:
    """Write the ordinary planner inputs together with the global rank labels."""
    return {
        "format": COMPOSED_FABRIC_FORMAT,
        "topology": topology_document(fabric.topology),
        "hierarchy": {
            "format": HIERARCHY_FORMAT,
            "groups": [
                {"leader": group.leader, "members": list(group.members)}
                for group in fabric.groups
            ],
        },
        "ranks": [
            {"rank": rank, "host": location.host, "device": location.device}
            for rank, location in enumerate(fabric.locations)
        ],
    }


def read_composed_fabric(value) -> ComposedFabric:
    """Read a resolved bundle and verify that its groups match the rank labels."""
    document = _record(
        value, "composed fabric", ("format", "topology", "hierarchy", "ranks")
    )
    if document["format"] != COMPOSED_FABRIC_FORMAT:
        raise ValueError(f"expected composed fabric format {COMPOSED_FABRIC_FORMAT}")
    topology = read_topology(document["topology"])
    groups = read_hierarchy(document["hierarchy"])
    _partition(topology, groups)
    locations = []
    for rank, item in enumerate(_array(document["ranks"], "fabric rank map")):
        entry = _record(item, "fabric rank", ("rank", "host", "device"))
        _integer(entry["rank"], "global fabric rank", 0)
        if entry["rank"] != rank:
            raise ValueError("fabric rank map must use consecutive ranks in order")
        locations.append(RankLocation(entry["host"], entry["device"]))
    if len(locations) != topology.ranks or len(set(locations)) != topology.ranks:
        raise ValueError("fabric rank map requires one unique location per rank")
    hosts = set()
    for group in groups:
        host = locations[group.leader].host
        if host in hosts or any(locations[rank].host != host for rank in group.members):
            raise ValueError(
                "fabric rank map and hierarchy must describe the same host groups"
            )
        hosts.add(host)
    return ComposedFabric(topology, groups, tuple(locations))
