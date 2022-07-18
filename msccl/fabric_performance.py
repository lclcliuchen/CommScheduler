# Licensed under the MIT License.

"""Bind fabric timing profiles to the current communicator rank order."""

from .fabric_io import _location
from .fabric_topology import ComposedFabric
from .io import _array, _record, topology_document
from .performance import (
    PERFORMANCE_FORMAT,
    PerformanceProfile,
    performance_profile_document,
    read_performance_profile,
)

FABRIC_PERFORMANCE_FORMAT = "msccl.fabric-performance/v2"


def _rank_index(fabric):
    if not isinstance(fabric, ComposedFabric):
        raise TypeError("fabric timing profiles require a composed fabric")
    ranks = {location: rank for rank, location in enumerate(fabric.locations)}
    if (
        len(fabric.locations) != fabric.topology.ranks
        or len(ranks) != fabric.topology.ranks
    ):
        raise ValueError("fabric timing profiles require one unique location per rank")
    return ranks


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
