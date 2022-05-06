# Licensed under the MIT License.

"""Compose named host devices, directed fabric links, and capacity groups."""

from collections.abc import Iterable
from dataclasses import dataclass
from urllib.parse import quote

from .hierarchy import RankGroup
from .model import CapacityGroup, Link, Topology, _integer


def _label(value, description):
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or not value.isprintable()
    ):
        raise ValueError(
            f"{description} must be a nonempty printable label without surrounding whitespace"
        )


@dataclass(frozen=True, order=True, slots=True)
class RankLocation:
    """A device label within one named host."""

    host: str
    device: str

    def __post_init__(self):
        _label(self.host, "host name")
        _label(self.device, "device label")


@dataclass(frozen=True, slots=True)
class FabricHost:
    """Local topology, device labels in local rank order, and a leader."""

    name: str
    topology: Topology
    devices: tuple[str, ...]
    leader: str

    def __post_init__(self):
        _label(self.name, "host name")
        if not isinstance(self.topology, Topology):
            raise TypeError("fabric host requires a Topology")
        if isinstance(self.devices, str):
            raise TypeError("host devices must be a sequence of labels")
        devices = tuple(self.devices)
        if len(devices) != self.topology.ranks:
            raise ValueError(
                f"host {self.name!r} needs one device label per local rank"
            )
        for device in devices:
            _label(device, "device label")
        if len(devices) != len(set(devices)):
            raise ValueError(f"host {self.name!r} repeats a device label")
        if self.leader not in devices:
            raise ValueError(f"host {self.name!r} leader must name a local device")
        object.__setattr__(self, "devices", devices)


@dataclass(frozen=True, slots=True)
class FabricLink:
    """A directed link between devices on distinct hosts."""

    source: RankLocation
    target: RankLocation
    capacity: int = 1
    cost: int = 1

    def __post_init__(self):
        if not isinstance(self.source, RankLocation) or not isinstance(
            self.target, RankLocation
        ):
            raise TypeError("fabric link endpoints must be rank locations")
        if self.source.host == self.target.host:
            raise ValueError("fabric links must connect different hosts")
        _integer(self.capacity, "fabric link capacity", 1)
        _integer(self.cost, "fabric link routing cost", 1)


@dataclass(frozen=True, slots=True)
class FabricCapacityGroup:
    """One shared limit covering named local or inter-host links."""

    name: str
    capacity: int
    links: tuple[tuple[RankLocation, RankLocation], ...]

    def __post_init__(self):
        _label(self.name, "fabric capacity group name")
        _integer(self.capacity, "fabric capacity group limit", 1)
        edges = []
        for pair in self.links:
            if (
                not isinstance(pair, (list, tuple))
                or len(pair) != 2
                or any(not isinstance(endpoint, RankLocation) for endpoint in pair)
            ):
                raise ValueError(
                    "fabric capacity group links must be pairs of rank locations"
                )
            edges.append(tuple(pair))
        object.__setattr__(self, "links", tuple(edges))


@dataclass(frozen=True, slots=True)
class ComposedFabric:
    """Flat topology, host partition, and a location for every global rank."""

    topology: Topology
    groups: tuple[RankGroup, ...]
    locations: tuple[RankLocation, ...]


def compose_fabric(
    hosts: Iterable[FabricHost],
    links: Iterable[FabricLink] = (),
    capacity_groups: Iterable[FabricCapacityGroup] = (),
) -> ComposedFabric:
    """Assign contiguous ranks per host and bind each explicitly directed link.

    Host order and each host's device order determine global rank order. Local
    capacity groups retain their limits under host-qualified names. Fabric
    capacity groups can cover local edges together with inter-host edges.
    """
    locations, groups, edges, limits = [], [], [], []
    names = set()
    for host in hosts:
        if not isinstance(host, FabricHost):
            raise TypeError("fabric hosts must be FabricHost records")
        if host.name in names:
            raise ValueError(f"duplicate fabric host {host.name!r}")
        names.add(host.name)
        start = len(locations)
        locations.extend(RankLocation(host.name, device) for device in host.devices)
        groups.append(
            RankGroup(
                start + host.devices.index(host.leader),
                tuple(range(start, len(locations))),
            )
        )
        edges.extend(
            Link(start + link.source, start + link.target, link.capacity, link.cost)
            for link in host.topology.links
        )
        limits.extend(
            CapacityGroup(
                f"{quote(host.name, safe='')}/{group.name}",
                group.capacity,
                tuple(
                    (start + source, start + target) for source, target in group.links
                ),
            )
            for group in host.topology.capacity_groups
        )
    if not groups:
        raise ValueError("fabric requires at least one host")
    ranks = {location: rank for rank, location in enumerate(locations)}

    def resolve(location):
        try:
            return ranks[location]
        except KeyError as error:
            raise ValueError(
                f"unknown device {location.device!r} on host {location.host!r}"
            ) from error

    for link in links:
        if not isinstance(link, FabricLink):
            raise TypeError("fabric links must be FabricLink records")
        edges.append(
            Link(resolve(link.source), resolve(link.target), link.capacity, link.cost)
        )
    for group in capacity_groups:
        if not isinstance(group, FabricCapacityGroup):
            raise TypeError("fabric limits must be FabricCapacityGroup records")
        limits.append(
            CapacityGroup(
                group.name,
                group.capacity,
                tuple(
                    (resolve(source), resolve(target)) for source, target in group.links
                ),
            )
        )
    topology = Topology(len(locations), tuple(edges), tuple(limits))
    return ComposedFabric(topology, tuple(groups), tuple(locations))
