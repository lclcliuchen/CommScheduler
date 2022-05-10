# Licensed under the MIT License.

"""Inspect native scratch reservations for verified runtime catalogs."""

from dataclasses import dataclass

from .catalog import CatalogEntry, RuntimeCatalog
from .model import _integer


@dataclass(frozen=True, slots=True)
class EntryScratch:
    """The scratch sizes registered for one XML program, in rank order."""

    id: str
    sha256: str
    collective: str
    protocol: str
    chunks_per_loop: int
    xml_max_bytes: int
    selection_max_bytes: int
    slots: tuple[int, ...]
    reserved_bytes: tuple[int, ...]

    @property
    def ranks(self) -> int:
        return len(self.slots)


def entry_scratch(entry: CatalogEntry) -> EntryScratch:
    """Price registration at the XML maximum even for narrower dispatch windows.

    The native calculation multiplies in an unsigned 64-bit size before
    division. An overflow at that step makes the program unsuitable even
    when a mathematical quotient would fit.
    """
    if not isinstance(entry, CatalogEntry):
        raise TypeError("entry scratch inspection requires a catalog entry")
    stats = entry.program.stats
    reserved = []
    for rank, slots in enumerate(stats.scratch_chunks):
        product = stats.max_bytes * slots
        if product >= 1 << 64:
            raise ValueError(
                f"entry {entry.id!r} rank {rank} exceeds the native scratch byte range"
            )
        reserved.append(product // stats.chunks_per_loop)
    return EntryScratch(
        id=entry.id,
        sha256=entry.sha256,
        collective=stats.collective,
        protocol=stats.protocol.value,
        chunks_per_loop=stats.chunks_per_loop,
        xml_max_bytes=stats.max_bytes,
        selection_max_bytes=min(entry.max_bytes, stats.supported_max_bytes),
        slots=stats.scratch_chunks,
        reserved_bytes=tuple(reserved),
    )


@dataclass(frozen=True, slots=True)
class RankScratch:
    """Maximum registration and every program attaining it for one rank."""

    rank: int
    reserved_bytes: int
    peak_entries: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CommunicatorScratch:
    """All candidate programs for one communicator size."""

    ranks: int
    entries: tuple[EntryScratch, ...]
    by_rank: tuple[RankScratch, ...]

    @property
    def peak_rank_bytes(self) -> int:
        return max(item.reserved_bytes for item in self.by_rank)

    @property
    def total_reserved_bytes(self) -> int:
        """Sum over ranks, assuming one instance of this communicator."""
        return sum(item.reserved_bytes for item in self.by_rank)


def _communicator(ranks, entries):
    ordered = tuple(entries)
    summaries = []
    for rank in range(ranks):
        maximum = max(item.reserved_bytes[rank] for item in ordered)
        leaders = tuple(
            item.id for item in ordered if item.reserved_bytes[rank] == maximum
        )
        summaries.append(RankScratch(rank, maximum, leaders))
    return CommunicatorScratch(ranks, ordered, tuple(summaries))


def catalog_scratch(
    catalog: RuntimeCatalog, *, ranks: int | None = None
) -> tuple[CommunicatorScratch, ...]:
    """Group all registered programs by communicator size in ascending order.

    Registration precedes per-call selection. Even a lower-priority program
    that never wins a particular query can determine a rank's allocation.
    """
    if not isinstance(catalog, RuntimeCatalog):
        raise TypeError("scratch inspection requires a RuntimeCatalog")
    if ranks is not None:
        _integer(ranks, "communicator size", 1)
    groups: dict[int, list[EntryScratch]] = {}
    for entry in catalog.entries:
        size = entry.program.stats.ranks
        if ranks is None or ranks == size:
            groups.setdefault(size, []).append(entry_scratch(entry))
    if ranks is not None and not groups:
        raise ValueError(f"catalog has no programs for {ranks} ranks")
    return tuple(_communicator(size, groups[size]) for size in sorted(groups))
