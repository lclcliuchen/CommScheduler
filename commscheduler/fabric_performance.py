# Licensed under the MIT License.

"""Bind fabric timing profiles to the current communicator rank order."""

from dataclasses import replace

from .fabric_io import _location
from .fabric_topology import ComposedFabric, _rank_index
from .io import _array, _record, topology_document
from .performance import (
    PERFORMANCE_FORMAT,
    PerformanceProfile,
    performance_profile_document,
    read_performance_profile,
)
from .topology_selection import _topology_with_retained_links, select_topology_ranks

FABRIC_PERFORMANCE_FORMAT = "commscheduler.fabric-performance/v2"


def read_fabric_performance_profile(
    fabric: ComposedFabric, value
) -> PerformanceProfile:
    """Resolve directed link endpoints and validate coverage of fabric resources."""
    ranks = _rank_index(fabric)
    document = _record(
        value,
        "fabric performance profile",
        ("format", "links"),
        ("groups", "reduction", "round_overhead_ns"),
    )
    if document["format"] != FABRIC_PERFORMANCE_FORMAT:
        raise ValueError(
            f"expected fabric performance profile format {FABRIC_PERFORMANCE_FORMAT}"
        )

    def resolve(value):
        location = _location(value)
        try:
            return ranks[location]
        except KeyError as error:
            raise ValueError(
                f"performance profile references unknown device {location.device!r} on host {location.host!r}"
            ) from error

    links = []
    for entry in _array(document["links"], "named link profiles"):
        link = _record(
            entry,
            "named link profile",
            ("source", "target", "startup_ns", "bytes_per_second"),
        )
        links.append(
            dict(link, source=resolve(link["source"]), target=resolve(link["target"]))
        )
    return read_performance_profile(
        dict(
            document,
            format=PERFORMANCE_FORMAT,
            topology=topology_document(fabric.topology),
            links=links,
        )
    )


def fabric_performance_profile_document(
    fabric: ComposedFabric, profile: PerformanceProfile
) -> dict:
    """Serialize a compatible timing profile using stable device labels."""
    _rank_index(fabric)
    if not isinstance(profile, PerformanceProfile):
        raise TypeError("fabric timing profiles require a PerformanceProfile")
    if fabric.topology != profile.topology:
        raise ValueError(
            "fabric and performance profile must describe the same topology"
        )
    document = performance_profile_document(profile)
    document["format"] = FABRIC_PERFORMANCE_FORMAT
    del document["topology"]
    for link in document["links"]:
        for endpoint in ("source", "target"):
            location = fabric.locations[link[endpoint]]
            link[endpoint] = [location.host, location.device]
    return document


def project_fabric_performance_profile(
    source: ComposedFabric,
    target: ComposedFabric,
    profile: PerformanceProfile,
    *,
    allow_removed_links: bool = False,
) -> PerformanceProfile:
    """Rebind rates to the selected devices, optionally permitting removed links."""
    if not isinstance(profile, PerformanceProfile):
        raise TypeError("fabric timing profiles require a PerformanceProfile")
    if type(allow_removed_links) is not bool:
        raise TypeError("allow_removed_links must be a boolean")
    source_ranks = _rank_index(source)
    _rank_index(target)
    if profile.topology != source.topology:
        raise ValueError(
            "source fabric and performance profile must describe the same topology"
        )
    old_ranks = []
    for device in target.locations:
        if device not in source_ranks:
            raise ValueError(
                f"target device {device.device!r} is absent on source host {device.host!r}"
            )
        old_ranks.append(source_ranks[device])
    expected = select_topology_ranks(source.topology, old_ranks)
    if allow_removed_links:
        keys = {(link.source, link.target) for link in target.topology.links}
        retained = {
            (link.source, link.target): link
            for link in expected.links
            if (link.source, link.target) in keys
        }
        expected = _topology_with_retained_links(
            expected.ranks, expected.capacity_groups, retained
        )
    if expected != target.topology:
        if allow_removed_links:
            raise ValueError(
                "surviving links and group limits must match the source fabric"
            )
        raise ValueError(
            "target topology differs from the graph induced by its source devices"
        )

    new_ranks = {old: new for new, old in enumerate(old_ranks)}
    surviving = {
        (old_ranks[link.source], old_ranks[link.target])
        for link in target.topology.links
    }
    group_names = {group.name for group in target.topology.capacity_groups}
    return replace(
        profile,
        topology=target.topology,
        links=tuple(
            replace(link, source=new_ranks[link.source], target=new_ranks[link.target])
            for link in profile.links
            if (link.source, link.target) in surviving
        ),
        groups=tuple(group for group in profile.groups if group.name in group_names),
    )
