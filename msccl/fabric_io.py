# Licensed under the MIT License.

"""Read named fabric layouts and persist their resolved rank mappings."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from .fabric_topology import (
    ComposedFabric,
    FabricCapacityGroup,
    FabricHost,
    FabricLink,
    RankLocation,
    _fabric_host_groups,
    compose_fabric,
)
from .hierarchy import hierarchy_document, read_hierarchy
from .io import (
    _array,
    _decode_unique_json,
    _local_asset_parts,
    _read_local_file,
    _record,
    read_topology,
    topology_document,
)
from .model import _integer
from .topology_import import parse_nvidia_smi_topology
from .topology_peer_access import parse_nvidia_peer_access, restrict_nvidia_peer_access
from .topology_selection import _topology_with_retained_links

FABRIC_LAYOUT_FORMAT = "msccl.fabric-layout/v2"
COMPOSED_FABRIC_FORMAT = "msccl.composed-fabric/v2"
_MAX_LAYOUT_BYTES = 32 * 1024 * 1024
_MAX_CAPTURE_BYTES = 8 * 1024 * 1024


def _location(value):
    endpoints = _array(value, "rank location")
    if len(endpoints) != 2:
        raise ValueError("rank location must contain a host and device label")
    return RankLocation(*endpoints)


def _capture_contents(entry, directory, kind):
    if directory is None:
        raise ValueError(f"{kind} paths require a capture directory")
    file = directory.joinpath(
        *_local_asset_parts(entry["path"], ".txt", f"{kind} path")
    ).resolve()
    if not file.is_relative_to(directory):
        raise ValueError(f"{kind} must resolve within the layout directory")
    data = _read_local_file(file, _MAX_CAPTURE_BYTES, kind)
    if "sha256" in entry:
        expected = entry["sha256"]
        if (
            not isinstance(expected, str)
            or len(expected) != 64
            or any(digit not in "0123456789abcdef" for digit in expected)
        ):
            raise ValueError(f"{kind} sha256 must be a lowercase hexadecimal digest")
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"{kind} checksum differs for {entry['path']!r}")
    return data.decode("utf-8")


def _capture(value, directory):
    entry = _record(
        value,
        "fabric capture reference",
        ("path",),
        ("sha256", "devices", "peer_access"),
    )
    imported = parse_nvidia_smi_topology(
        _capture_contents(entry, directory, "fabric capture")
    )
    if "devices" in entry:
        imported = imported.select_devices(
            _array(entry["devices"], "visible capture devices")
        )
    references = _array(entry.get("peer_access", []), "peer access captures")
    if not references:
        return imported, imported
    reports = (
        parse_nvidia_peer_access(
            _capture_contents(
                _record(
                    reference, "peer access capture reference", ("path",), ("sha256",)
                ),
                directory,
                "peer access capture",
            )
        )
        for reference in references
    )
    return imported, restrict_nvidia_peer_access(imported, reports)


def _host(value, directory):
    entry = _record(
        value, "fabric host", ("name", "leader"), ("topology", "devices", "capture")
    )
    if "capture" in entry:
        if "topology" in entry or "devices" in entry:
            raise ValueError(
                "a fabric capture supplies both local topology and device labels"
            )
        imported, restricted = _capture(entry["capture"], directory)
        host = FabricHost(
            entry["name"], imported.topology, imported.gpu_labels, entry["leader"]
        )
        if restricted is imported:
            return host, ()
        links = set(imported.topology.links) - set(restricted.topology.links)
        return host, tuple(
            (
                RankLocation(host.name, host.devices[link.source]),
                RankLocation(host.name, host.devices[link.target]),
            )
            for link in links
        )
    if "topology" not in entry or "devices" not in entry:
        raise ValueError(
            "a fabric host needs a topology and device labels, or a capture reference"
        )
    return (
        FabricHost(
            entry["name"],
            read_topology(entry["topology"]),
            tuple(_array(entry["devices"], "fabric host devices")),
            entry["leader"],
        ),
        (),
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


def read_fabric_layout(value, *, capture_directory=None) -> ComposedFabric:
    """Resolve a decoded fabric layout to a flat graph and rank mapping."""
    document = _record(
        value, "fabric layout", ("format", "hosts"), ("links", "capacity_groups")
    )
    if document["format"] != FABRIC_LAYOUT_FORMAT:
        raise ValueError(f"expected fabric layout format {FABRIC_LAYOUT_FORMAT}")
    directory = (
        Path(capture_directory).resolve() if capture_directory is not None else None
    )
    hosts = tuple(
        _host(host, directory) for host in _array(document["hosts"], "fabric hosts")
    )
    fabric = compose_fabric(
        (host for host, _ in hosts),
        map(_link, _array(document.get("links", []), "fabric links")),
        map(
            _group,
            _array(document.get("capacity_groups", []), "fabric capacity groups"),
        ),
    )
    blocked = {edge for _, unavailable in hosts for edge in unavailable}
    if not blocked:
        return fabric
    topology = fabric.topology
    retained = {
        (link.source, link.target): link
        for link in topology.links
        if (fabric.locations[link.source], fabric.locations[link.target]) not in blocked
    }
    return replace(
        fabric,
        topology=_topology_with_retained_links(
            topology.ranks, topology.capacity_groups, retained
        ),
    )


def load_fabric_layout(path) -> ComposedFabric:
    """Read a layout and resolve its local capture paths beside the manifest."""
    file = Path(path).resolve()
    document = _decode_unique_json(
        _read_local_file(file, _MAX_LAYOUT_BYTES, "fabric layout"), "fabric layout"
    )
    return read_fabric_layout(document, capture_directory=file.parent)


def composed_fabric_document(fabric: ComposedFabric) -> dict:
    """Write the ordinary planner inputs together with the global rank labels."""
    return {
        "format": COMPOSED_FABRIC_FORMAT,
        "topology": topology_document(fabric.topology),
        "hierarchy": hierarchy_document(fabric.groups),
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
    locations = []
    for rank, item in enumerate(_array(document["ranks"], "fabric rank map")):
        entry = _record(item, "fabric rank", ("rank", "host", "device"))
        _integer(entry["rank"], "global fabric rank", 0)
        if entry["rank"] != rank:
            raise ValueError("fabric rank map must use consecutive ranks in order")
        locations.append(RankLocation(entry["host"], entry["device"]))
    if len(locations) != topology.ranks or len(set(locations)) != topology.ranks:
        raise ValueError("fabric rank map requires one unique location per rank")
    _fabric_host_groups(topology, groups, locations)
    return ComposedFabric(topology, groups, tuple(locations))
