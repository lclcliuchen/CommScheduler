# Licensed under the MIT License.

"""Inspect native scratch reservations for verified runtime catalogs."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass

from .catalog import CatalogEntry, CatalogQuery, RuntimeCatalog
from .model import _integer

SCRATCH_FORMAT = "msccl.catalog-scratch/v1"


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
    return EntryScratch(
        id=entry.id,
        sha256=entry.sha256,
        collective=stats.collective,
        protocol=stats.protocol.value,
        chunks_per_loop=stats.chunks_per_loop,
        xml_max_bytes=stats.max_bytes,
        selection_max_bytes=min(entry.max_bytes, stats.supported_max_bytes),
        slots=stats.scratch_chunks,
        reserved_bytes=_registration_scratch_bytes(stats, f"entry {entry.id!r}"),
    )


def _registration_scratch_bytes(stats, description):
    reserved = []
    for rank, slots in enumerate(stats.scratch_chunks):
        product = stats.max_bytes * slots
        if product >= 1 << 64:
            raise ValueError(
                f"{description} rank {rank} exceeds the native scratch byte range"
            )
        reserved.append(product // stats.chunks_per_loop)
    return tuple(reserved)


@dataclass(frozen=True, slots=True)
class RankScratch:
    """Maximum registration and every program attaining it for one rank."""

    rank: int
    reserved_bytes: int
    peak_entries: tuple[str, ...]
    limit_bytes: int | None = None

    @property
    def excess_bytes(self) -> int:
        """Additional bytes required for this rank under the supplied cap."""
        if self.limit_bytes is None:
            return 0
        return max(0, self.reserved_bytes - self.limit_bytes)


@dataclass(frozen=True, slots=True)
class CommunicatorScratch:
    """All candidate programs for one communicator size."""

    ranks: int
    entries: tuple[EntryScratch, ...]
    by_rank: tuple[RankScratch, ...]

    @property
    def fits(self) -> bool:
        return not any(rank.excess_bytes for rank in self.by_rank)

    @property
    def peak_rank_bytes(self) -> int:
        return max(item.reserved_bytes for item in self.by_rank)

    @property
    def total_reserved_bytes(self) -> int:
        """Sum over ranks, assuming one instance of this communicator."""
        return sum(item.reserved_bytes for item in self.by_rank)


def _cap(value):
    if type(value) is not int or not 0 <= value < 1 << 64:
        raise ValueError("scratch byte limit must be an unsigned 64-bit integer")
    return value


def _limits(ranks, maximum, overrides):
    if overrides is None:
        return {}
    if ranks is None:
        raise ValueError("rank limits require an explicit communicator size")
    if not isinstance(overrides, Mapping):
        raise TypeError("rank limits require a mapping from rank to bytes")
    result = {}
    for rank, limit in overrides.items():
        _integer(rank, "rank", 0)
        if rank >= ranks:
            raise ValueError(f"rank {rank} is outside the {ranks}-rank communicator")
        limit = _cap(limit)
        result[rank] = limit if maximum is None else min(limit, maximum)
    return result


def _communicator(ranks, entries, limit, limits):
    ordered = tuple(entries)
    summaries = []
    for rank in range(ranks):
        maximum = max(item.reserved_bytes[rank] for item in ordered)
        leaders = tuple(
            item.id for item in ordered if item.reserved_bytes[rank] == maximum
        )
        summaries.append(RankScratch(rank, maximum, leaders, limits.get(rank, limit)))
    return CommunicatorScratch(ranks, ordered, tuple(summaries))


def catalog_scratch(
    catalog: RuntimeCatalog,
    *,
    ranks: int | None = None,
    max_scratch_bytes: int | None = None,
    rank_limits: Mapping[int, int] | None = None,
) -> tuple[CommunicatorScratch, ...]:
    """Group all registered programs by communicator size in ascending order.

    Registration precedes per-call selection. Even a lower-priority program
    that never wins a particular query can determine a rank's allocation.
    A rank-specific limit requires a communicator size. Where both limits
    apply, the smaller value governs.
    """
    if not isinstance(catalog, RuntimeCatalog):
        raise TypeError("scratch inspection requires a RuntimeCatalog")
    if ranks is not None:
        _integer(ranks, "communicator size", 1)
    if max_scratch_bytes is not None:
        _cap(max_scratch_bytes)
    limits = _limits(ranks, max_scratch_bytes, rank_limits)
    groups: dict[int, list[EntryScratch]] = {}
    for entry in catalog.entries:
        size = entry.program.stats.ranks
        if ranks is None or ranks == size:
            groups.setdefault(size, []).append(entry_scratch(entry))
    if ranks is not None and not groups:
        raise ValueError(f"catalog has no programs for {ranks} ranks")
    return tuple(
        _communicator(size, groups[size], max_scratch_bytes, limits)
        for size in sorted(groups)
    )


@dataclass(frozen=True, slots=True)
class CallScratch:
    """One dispatch decision and the temporary storage used during its call."""

    entry: EntryScratch
    message_bytes: int
    required_bytes: tuple[int, ...]


def call_scratch(catalog: RuntimeCatalog, query: CatalogQuery) -> CallScratch | None:
    """Price one matching invocation using the catalog's existing dispatch policy.

    An unmatched query has no XML scratch estimate. A successful selection
    with all-zero requirements is reported explicitly.
    """
    if not isinstance(catalog, RuntimeCatalog):
        raise TypeError("call scratch inspection requires a RuntimeCatalog")
    selected = catalog.select(query)
    if selected is None:
        return None
    entry = entry_scratch(selected)
    # Selection enforces complete loop chunks after collective expansion.
    chunk_bytes = query.message_bytes // entry.chunks_per_loop
    required = tuple(count * chunk_bytes for count in entry.slots)
    return CallScratch(entry, query.message_bytes, required)


def scratch_document(
    catalog: RuntimeCatalog,
    *,
    ranks: int | None = None,
    max_scratch_bytes: int | None = None,
    rank_limits: Mapping[int, int] | None = None,
) -> dict:
    """Summarize verified XML identities, reservations and effective byte caps."""
    groups = catalog_scratch(
        catalog,
        ranks=ranks,
        max_scratch_bytes=max_scratch_bytes,
        rank_limits=rank_limits,
    )
    return {
        "format": SCRATCH_FORMAT,
        "fits": all(group.fits for group in groups),
        "communicators": [
            {
                "ranks": group.ranks,
                "fits": group.fits,
                "peak_rank_bytes": group.peak_rank_bytes,
                "total_reserved_bytes": group.total_reserved_bytes,
                "entries": [
                    {
                        **asdict(entry),
                        "slots": list(entry.slots),
                        "reserved_bytes": list(entry.reserved_bytes),
                    }
                    for entry in group.entries
                ],
                "by_rank": [
                    {
                        **asdict(row),
                        "peak_entries": list(row.peak_entries),
                        "excess_bytes": row.excess_bytes,
                    }
                    for row in group.by_rank
                ],
            }
            for group in groups
        ],
    }
