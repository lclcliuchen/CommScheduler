# Licensed under the MIT License.

"""Topology and round-based collective execution records."""

from dataclasses import dataclass
from enum import StrEnum


def _integer(value, name, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer greater than or equal to {minimum}")


@dataclass(frozen=True, order=True, slots=True)
class Link:
    source: int
    target: int
    capacity: int = 1
    cost: int = 1

    def __post_init__(self):
        _integer(self.source, "link source", 0)
        _integer(self.target, "link target", 0)
        _integer(self.capacity, "link capacity", 1)
        _integer(self.cost, "link routing cost", 1)
        if self.source == self.target:
            raise ValueError("topology links must connect different ranks")


@dataclass(frozen=True, order=True, slots=True)
class CapacityGroup:
    """Limit the combined transfers on a set of directed links per round."""

    name: str
    capacity: int
    links: tuple[tuple[int, int], ...]

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name or self.name != self.name.strip():
            raise ValueError("capacity group name must be nonempty with no surrounding whitespace")
        _integer(self.capacity, "capacity group limit", 1)
        edges = set()
        for pair in self.links:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError("capacity group links must be [source, target] pairs")
            source, target = pair
            _integer(source, "capacity group link source", 0)
            _integer(target, "capacity group link target", 0)
            if source == target:
                raise ValueError("capacity group links must connect different ranks")
            if (source, target) in edges:
                raise ValueError(f"duplicate link {source}->{target} in capacity group {self.name!r}")
            edges.add((source, target))
        if not edges:
            raise ValueError("capacity group must include at least one link")
        object.__setattr__(self, "links", tuple(sorted(edges)))


@dataclass(frozen=True, slots=True)
class Topology:
    ranks: int
    links: tuple[Link, ...]
    capacity_groups: tuple[CapacityGroup, ...] = ()

    def __post_init__(self):
        _integer(self.ranks, "rank count", 1)
        links = tuple(self.links)
        if any(not isinstance(link, Link) for link in links):
            raise ValueError("topology links must be Link records")
        edges = set()
        for link in links:
            edge = (link.source, link.target)
            if max(edge) >= self.ranks:
                raise ValueError(f"link {link.source}->{link.target} is outside the topology")
            if edge in edges:
                raise ValueError(f"duplicate link {link.source}->{link.target}")
            edges.add(edge)
        object.__setattr__(self, "links", tuple(sorted(links)))

        groups = tuple(self.capacity_groups)
        names = set()
        for group in groups:
            if not isinstance(group, CapacityGroup):
                raise ValueError("topology capacity groups must be CapacityGroup records")
            if group.name in names:
                raise ValueError(f"duplicate capacity group {group.name!r}")
            for source, target in group.links:
                if (source, target) not in edges:
                    raise ValueError(f"capacity group {group.name!r} references missing link {source}->{target}")
            names.add(group.name)
        object.__setattr__(self, "capacity_groups", tuple(sorted(groups)))

    def groups_by_link(self) -> dict[tuple[int, int], list[CapacityGroup]]:
        groups = {(link.source, link.target): [] for link in self.links}
        for group in self.capacity_groups:
            for edge in group.links:
                groups[edge].append(group)
        return groups

    @classmethod
    def preset(cls, name, ranks, capacity=1):
        _integer(ranks, "rank count", 1)
        _integer(capacity, "link capacity", 1)
        if name == "complete":
            edges = ((source, target) for source in range(ranks) for target in range(ranks) if source != target)
        elif name == "ring":
            edges = ((source, (source + 1) % ranks) for source in range(ranks) if ranks > 1)
        elif name == "line":
            edges = (edge for rank in range(ranks - 1) for edge in ((rank, rank + 1), (rank + 1, rank)))
        else:
            raise ValueError(f"unknown topology preset {name!r}")
        return cls(ranks, tuple(Link(source, target, capacity) for source, target in edges))


class Collective(StrEnum):
    ALLGATHER = "allgather"
    ALLREDUCE = "allreduce"
    ALLTOALL = "alltoall"
    BROADCAST = "broadcast"
    REDUCE_SCATTER = "reduce-scatter"


@dataclass(frozen=True, slots=True)
class Request:
    collective: Collective
    chunks: int
    root: int | None = None

    def __post_init__(self):
        try:
            collective = Collective(self.collective)
        except ValueError as error:
            raise ValueError(f"unsupported collective {self.collective!r}") from error
        object.__setattr__(self, "collective", collective)
        _integer(self.chunks, "chunk count", 1)
        if collective is Collective.BROADCAST:
            _integer(self.root, "broadcast root", 0)
        elif self.root is not None:
            raise ValueError("root is only used by broadcast")

    def check_ranks(self, ranks):
        if self.root is not None and self.root >= ranks:
            raise ValueError(f"broadcast root {self.root} is outside the topology")

    def input_count(self, ranks, rank):
        if self.collective is Collective.BROADCAST and rank != self.root:
            return 0
        if self.collective in (Collective.ALLTOALL, Collective.REDUCE_SCATTER):
            return ranks * self.chunks
        return self.chunks

    def output_count(self, ranks):
        if self.collective in (Collective.ALLGATHER, Collective.ALLTOALL):
            return ranks * self.chunks
        return self.chunks


@dataclass(frozen=True, order=True, slots=True)
class Slot:
    rank: int
    index: int

    def __post_init__(self):
        _integer(self.rank, "slot rank", 0)
        _integer(self.index, "slot index", 0)


@dataclass(frozen=True, slots=True)
class Transfer:
    source: Slot
    target: Slot

    def __post_init__(self):
        if not isinstance(self.source, Slot) or not isinstance(self.target, Slot):
            raise ValueError("transfer operands must be Slot records")
        if self.source.rank == self.target.rank:
            raise ValueError("transfers must cross a directed topology link")


@dataclass(frozen=True, slots=True)
class Reduce:
    sources: tuple[Slot, ...]
    target: Slot

    def __post_init__(self):
        sources = tuple(self.sources)
        if not isinstance(self.target, Slot) or any(not isinstance(src, Slot) for src in sources):
            raise ValueError("reduction operands must be Slot records")
        if len(sources) < 2 or len(set(sources)) != len(sources):
            raise ValueError("reductions require at least two distinct source slots")
        if any(source.rank != self.target.rank for source in sources):
            raise ValueError("reductions are local to one rank")
        object.__setattr__(self, "sources", sources)


Operation = Transfer | Reduce


@dataclass(frozen=True, slots=True)
class Plan:
    topology: Topology
    request: Request
    rounds: tuple[tuple[Operation, ...], ...]
    outputs: tuple[tuple[int, ...], ...]

    def __post_init__(self):
        if not isinstance(self.topology, Topology) or not isinstance(self.request, Request):
            raise ValueError("plan requires a Topology and a Request")
        ranks = self.topology.ranks
        self.request.check_ranks(ranks)
        rounds = tuple(tuple(operations) for operations in self.rounds)
        outputs = tuple(tuple(slots) for slots in self.outputs)
        if len(outputs) != ranks or any(len(row) != self.request.output_count(ranks) for row in outputs):
            raise ValueError("plan output slots do not match the collective shape")
        for row in outputs:
            for slot in row:
                _integer(slot, "output slot", 0)
        for operations in rounds:
            if any(not isinstance(op, (Transfer, Reduce)) for op in operations):
                raise ValueError("plan rounds must contain Transfer or Reduce operations")
        object.__setattr__(self, "rounds", rounds)
        object.__setattr__(self, "outputs", outputs)
