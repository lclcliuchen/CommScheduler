# Licensed under the MIT License.

"""Topology and round-based collective execution records."""

from dataclasses import dataclass, field
from enum import StrEnum


def _integer(value, name, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(
            f"{name} must be an integer greater than or equal to {minimum}"
        )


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
        if (
            not isinstance(self.name, str)
            or not self.name
            or self.name != self.name.strip()
        ):
            raise ValueError(
                "capacity group name must be nonempty with no surrounding whitespace"
            )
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
                raise ValueError(
                    f"duplicate link {source}->{target} in capacity group {self.name!r}"
                )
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
                raise ValueError(
                    f"link {link.source}->{link.target} is outside the topology"
                )
            if edge in edges:
                raise ValueError(f"duplicate link {link.source}->{link.target}")
            edges.add(edge)
        object.__setattr__(self, "links", tuple(sorted(links)))

        groups = tuple(self.capacity_groups)
        names = set()
        for group in groups:
            if not isinstance(group, CapacityGroup):
                raise ValueError(
                    "topology capacity groups must be CapacityGroup records"
                )
            if group.name in names:
                raise ValueError(f"duplicate capacity group {group.name!r}")
            for source, target in group.links:
                if (source, target) not in edges:
                    raise ValueError(
                        f"capacity group {group.name!r} references missing link {source}->{target}"
                    )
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
            edges = (
                (source, target)
                for source in range(ranks)
                for target in range(ranks)
                if source != target
            )
        elif name == "ring":
            edges = (
                (source, (source + 1) % ranks) for source in range(ranks) if ranks > 1
            )
        elif name == "line":
            edges = (
                edge
                for rank in range(ranks - 1)
                for edge in ((rank, rank + 1), (rank + 1, rank))
            )
        else:
            raise ValueError(f"unknown topology preset {name!r}")
        return cls(
            ranks, tuple(Link(source, target, capacity) for source, target in edges)
        )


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


@dataclass(frozen=True, order=True)
class Slot:
    __slots__ = ("rank", "index", "_hash")
    rank: int
    index: int

    def __post_init__(self):
        if type(self.rank) is not int or self.rank < 0:
            raise ValueError(
                "slot rank must be an integer greater than or equal to 0"
            )
        if type(self.index) is not int or self.index < 0:
            raise ValueError(
                "slot index must be an integer greater than or equal to 0"
            )
        object.__setattr__(self, "_hash", (self.rank * 1000003) ^ self.index)

    def __hash__(self):
        return self._hash

    def __reduce__(self):
        return (Slot, (self.rank, self.index))


@dataclass(frozen=True, slots=True)
class CustomRequest:
    """Specify each rank's initial slots and the input sources of each output."""

    input_counts: tuple[int, ...]
    output_sources: tuple[tuple[tuple[Slot, ...], ...], ...]

    def __post_init__(self):
        counts = tuple(self.input_counts)
        rows = tuple(tuple(row) for row in self.output_sources)
        if not counts or len(rows) != len(counts):
            raise ValueError(
                "custom collective needs an input count and an output row for each rank"
            )
        if not any(rows):
            raise ValueError("custom collective requires at least one output")
        for count in counts:
            _integer(count, "custom collective input count", 0)
        normalized = []
        for rank, row in enumerate(rows):
            outputs = []
            for output, sources in enumerate(row):
                sources = tuple(sources)
                label = f"custom collective rank {rank} output {output}"
                if not sources or any(
                    not isinstance(source, Slot) for source in sources
                ):
                    raise ValueError(f"{label} requires one or more input slots")
                if len(set(sources)) != len(sources):
                    raise ValueError(f"{label} repeats an input slot")
                for source in sources:
                    if (
                        source.rank >= len(counts)
                        or source.index >= counts[source.rank]
                    ):
                        raise ValueError(
                            f"{label} references nonexistent input {source.rank}:{source.index}"
                        )
                outputs.append(tuple(sorted(sources)))
            normalized.append(tuple(outputs))
        object.__setattr__(self, "input_counts", counts)
        object.__setattr__(self, "output_sources", tuple(normalized))

    def check_ranks(self, ranks):
        if len(self.input_counts) != ranks:
            raise ValueError(
                f"custom collective rank count {len(self.input_counts)} does not match topology rank count {ranks}"
            )

    def input_count(self, ranks, rank):
        return self.input_counts[rank]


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
        target = self.target
        if not isinstance(target, Slot):
            raise ValueError("reduction operands must be Slot records")
        if len(sources) == 2:
            first, second = sources
            if not isinstance(first, Slot) or not isinstance(second, Slot):
                raise ValueError("reduction operands must be Slot records")
            if first == second:
                raise ValueError(
                    "reductions require at least two distinct source slots"
                )
            if first.rank != target.rank or second.rank != target.rank:
                raise ValueError("reductions are local to one rank")
            object.__setattr__(self, "sources", sources)
            return
        for source in sources:
            if not isinstance(source, Slot):
                raise ValueError("reduction operands must be Slot records")
        if len(sources) < 2 or len(set(sources)) != len(sources):
            raise ValueError("reductions require at least two distinct source slots")
        for source in sources:
            if source.rank != target.rank:
                raise ValueError("reductions are local to one rank")
        object.__setattr__(self, "sources", sources)


Operation = Transfer | Reduce


@dataclass(frozen=True, slots=True)
class Plan:
    topology: Topology
    request: Request | CustomRequest
    rounds: tuple[tuple[Operation, ...], ...]
    outputs: tuple[tuple[int, ...], ...]
    _input_slots: tuple | None = field(
        init=False, default=None, repr=False, compare=False
    )
    _output_slots: tuple | None = field(
        init=False, default=None, repr=False, compare=False
    )
    _origin_layout: tuple | None = field(
        init=False, default=None, repr=False, compare=False
    )
    _charge_profile: tuple | None = field(
        init=False, default=None, repr=False, compare=False
    )
    _execution_layout: tuple | None = field(
        init=False, default=None, repr=False, compare=False
    )
    _hash_cache: int | None = field(
        init=False, default=None, repr=False, compare=False
    )

    def __hash__(self):
        cached = self._hash_cache
        if cached is None:
            cached = hash((self.topology, self.request, self.rounds, self.outputs))
            object.__setattr__(self, "_hash_cache", cached)
        return cached

    def __post_init__(self):
        if not isinstance(self.topology, Topology) or not isinstance(
            self.request, (Request, CustomRequest)
        ):
            raise ValueError("plan requires a Topology and a collective request")
        ranks = self.topology.ranks
        self.request.check_ranks(ranks)
        rounds = tuple(tuple(operations) for operations in self.rounds)
        outputs = tuple(tuple(slots) for slots in self.outputs)
        if isinstance(self.request, CustomRequest):
            output_counts = tuple(map(len, self.request.output_sources))
        else:
            output_counts = (self.request.output_count(ranks),) * ranks
        if tuple(map(len, outputs)) != output_counts:
            raise ValueError("plan output slots do not match the collective shape")
        for row in outputs:
            for slot in row:
                if type(slot) is not int or slot < 0:
                    raise ValueError(
                        "output slot must be an integer greater than or equal to 0"
                    )
        for operations in rounds:
            for operation in operations:
                if not isinstance(operation, (Transfer, Reduce)):
                    raise ValueError(
                        "plan rounds must contain Transfer or Reduce operations"
                    )
        object.__setattr__(self, "rounds", rounds)
        object.__setattr__(self, "outputs", outputs)
