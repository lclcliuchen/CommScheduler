# Licensed under the MIT License.

"""Compose named host devices, directed fabric links, and capacity groups."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import permutations
from urllib.parse import quote

from .hierarchy import RankGroup, _partition
from .model import CapacityGroup, Link, Topology, _integer
from .topology_selection import select_topology_ranks

DEFAULT_FABRIC_REPLICATION_WORK_ITEMS = 100_000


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


def _rank_index(fabric):
    if not isinstance(fabric, ComposedFabric):
        raise TypeError("rank lookup requires a composed fabric")
    ranks = {location: rank for rank, location in enumerate(fabric.locations)}
    if (
        len(fabric.locations) != fabric.topology.ranks
        or len(ranks) != fabric.topology.ranks
    ):
        raise ValueError("fabric rank lookup requires one unique location per rank")
    return ranks


def _fabric_host_groups(topology, groups, locations):
    _partition(topology, groups)
    hosts = {}
    for group in groups:
        host = locations[group.leader].host
        if host in hosts or any(locations[rank].host != host for rank in group.members):
            raise ValueError(
                "fabric rank map and hierarchy must describe the same host groups"
            )
        hosts[host] = group
    return hosts


def select_fabric_devices(
    fabric: ComposedFabric,
    devices: Iterable[RankLocation],
    *,
    leaders: Iterable[RankLocation] = (),
) -> ComposedFabric:
    """Extract a communicator in the supplied device order from a resolved fabric.

    A surviving host keeps its leader unless an explicit selected replacement
    is provided. Links and shared capacities are restricted to surviving devices.
    """
    ranks = _rank_index(fabric)
    original_groups = _fabric_host_groups(
        fabric.topology, fabric.groups, fabric.locations
    )
    new_ranks, old_ranks = {}, []
    members = defaultdict(list)
    for new, device in enumerate(devices):
        if not isinstance(device, RankLocation):
            raise TypeError("selected fabric devices must be RankLocation records")
        if device not in ranks:
            raise ValueError(
                f"selected fabric device {device.device!r} is unknown on {device.host!r}"
            )
        if device in new_ranks:
            raise ValueError(
                f"fabric selection repeats device {device.device!r} on {device.host!r}"
            )
        new_ranks[device] = new
        old_ranks.append(ranks[device])
        members[device.host].append(new)

    topology = select_topology_ranks(fabric.topology, old_ranks)
    replacements = {}
    for device in leaders:
        if not isinstance(device, RankLocation):
            raise TypeError("replacement leaders must be RankLocation records")
        if device not in new_ranks:
            raise ValueError(
                f"replacement leader {device.device!r} on {device.host!r} must be selected"
            )
        if device.host in replacements:
            raise ValueError(
                f"fabric selection names multiple leaders for {device.host!r}"
            )
        replacements[device.host] = device

    groups = []
    for host, group in members.items():
        original_leader = fabric.locations[original_groups[host].leader]
        leader = replacements.get(host, original_leader)
        if leader not in new_ranks:
            raise ValueError(
                f"select a replacement for excluded leader {leader.device!r} on {host!r}"
            )
        groups.append(RankGroup(new_ranks[leader], tuple(group)))
    return ComposedFabric(topology, tuple(groups), tuple(new_ranks))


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


def replicate_fabric(
    local: Topology,
    host_names: Iterable[str],
    *,
    remote_capacity: int = 1,
    remote_cost: int = 1,
    ingress_capacity: int | None = None,
    egress_capacity: int | None = None,
    leader: int = 0,
    devices: tuple[str, ...] | None = None,
    max_work_items: int = DEFAULT_FABRIC_REPLICATION_WORK_ITEMS,
) -> ComposedFabric:
    """Replicate one local graph and optionally bound each host's fabric ports.

    Every device on one host gets a directed link to every device on another.
    An ingress or egress cap limits their shared transfers per host and round.
    """
    if not isinstance(local, Topology):
        raise TypeError("fabric replication requires a local Topology")
    if isinstance(host_names, str):
        raise TypeError("fabric host names must be a sequence")
    names = tuple(host_names)
    if not names:
        raise ValueError("fabric replication requires at least one host name")
    for name in names:
        _label(name, "host name")
    if len(names) != len(set(names)):
        raise ValueError("fabric replication repeats a host name")
    _integer(leader, "local fabric leader", 0)
    if leader >= local.ranks:
        raise ValueError("local fabric leader is outside the topology")
    _integer(remote_capacity, "remote link capacity", 1)
    _integer(remote_cost, "remote link cost", 1)
    _integer(max_work_items, "fabric replication work budget", 1)
    ports = {
        direction: capacity
        for direction, capacity in (
            ("ingress", ingress_capacity),
            ("egress", egress_capacity),
        )
        if capacity is not None
    }
    for direction, capacity in ports.items():
        _integer(capacity, f"fabric {direction} capacity", 1)
    local_items = (
        local.ranks
        + len(local.links)
        + sum(1 + len(group.links) for group in local.capacity_groups)
    )
    remote_links = len(names) * (len(names) - 1) * local.ranks**2
    if local_items * len(names) + remote_links * (len(ports) + 1) > max_work_items:
        raise ValueError("fabric replication exceeds its work budget")

    if isinstance(devices, str):
        raise TypeError("fabric devices must be a sequence of labels")
    labels = tuple(map(str, range(local.ranks))) if devices is None else tuple(devices)
    if len(labels) != local.ranks:
        raise ValueError("fabric replication needs one device label per local rank")
    hosts = tuple(FabricHost(name, local, labels, labels[leader]) for name in names)
    location_rows = tuple(
        tuple(RankLocation(name, label) for label in labels) for name in names
    )
    links = tuple(
        FabricLink(source, target, remote_capacity, remote_cost)
        for source_row, target_row in permutations(location_rows, 2)
        for source in source_row
        for target in target_row
    )
    limits = []
    for direction, limit in ports.items():
        per_host = defaultdict(list)
        for link in links:
            gateway = link.target if direction == "ingress" else link.source
            per_host[gateway.host].append((link.source, link.target))
        limits.extend(
            FabricCapacityGroup(
                f"fabric-{direction}:{quote(host, safe='')}", limit, tuple(edges)
            )
            for host, edges in per_host.items()
        )
    return compose_fabric(hosts, links, limits)
