# Licensed under the MIT License.

"""Find the smallest native registration window that preserves catalog calls."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass

from .catalog import CatalogEntry, RuntimeCatalog
from .catalog_memory import _cap, _limits
from .model import _integer
from .scalars import DType, _element_bytes


@dataclass(frozen=True, slots=True)
class MessageSpan:
    """All aligned messages for one scalar contract, independent of priority."""

    dtype: DType | None
    element_bytes: int
    first_bytes: int
    last_bytes: int
    stride_bytes: int

    @property
    def sizes(self) -> range:
        return range(self.first_bytes, self.last_bytes + 1, self.stride_bytes)


def message_spans(entry: CatalogEntry) -> tuple[MessageSpan, ...]:
    """List every usable width or named dtype, skipping empty alignments."""
    if not isinstance(entry, CatalogEntry):
        raise TypeError("message spans require a catalog entry")
    if entry.dtypes is None:
        contracts = ((None, width) for width in (1, 2, 4, 8))
    else:
        contracts = ((kind, _element_bytes(kind, None)) for kind in entry.dtypes)
    spans = []
    for dtype, width in contracts:
        sizes = entry.compatible_message_bytes(width, dtype=dtype)
        if sizes:
            spans.append(MessageSpan(dtype, width, sizes[0], sizes[-1], sizes.step))
    return tuple(spans)


def preserving_max_bytes(entry: CatalogEntry) -> int:
    """Minimum exclusive XML maximum retaining every eligible message.

    Every validated entry has a reachable call. Retain lower-priority matches
    as well, since the caller can narrow the protocol or topology at dispatch.
    """
    return max(span.last_bytes for span in message_spans(entry)) + 1


_NATIVE_MAX = (1 << 64) - 1


@dataclass(frozen=True, slots=True)
class RankCapacity:
    """Native reservation arithmetic on one rank of a particular program."""

    rank: int
    slots: int
    limit_bytes: int | None
    safe_max_bytes: int
    current_reserved_bytes: int | None
    preserving_reserved_bytes: int | None


@dataclass(frozen=True, slots=True)
class EntryCapacity:
    """Compare the current and tightest dispatch-preserving registrations."""

    id: str
    sha256: str
    xml_max_bytes: int
    preserving_max_bytes: int
    by_rank: tuple[RankCapacity, ...]

    @property
    def safe_max_bytes(self) -> int:
        """Largest XML maximum allowed by the existing ceiling and all limits."""
        return min(row.safe_max_bytes for row in self.by_rank)

    @property
    def fits(self) -> bool:
        return self.preserving_max_bytes <= self.safe_max_bytes

    @property
    def blocking_ranks(self) -> tuple[int, ...]:
        return tuple(
            row.rank
            for row in self.by_rank
            if row.safe_max_bytes < self.preserving_max_bytes
        )


def _reserved_bytes(upper, slots, chunks):
    product = upper * slots
    return product // chunks if product <= _NATIVE_MAX else None


def entry_capacity(
    entry: CatalogEntry,
    *,
    max_scratch_bytes: int | None = None,
    rank_limits: Mapping[int, int] | None = None,
) -> EntryCapacity:
    """Solve the registration inequality on each rank with integer arithmetic.

    A limit of L bytes permits floor(upper * slots / chunks) <= L.
    The dividend must also fit the native unsigned 64-bit multiplication.
    An overflowing reservation is represented as None even if its quotient
    would fit. Zero slots never constrain the XML bound.
    """
    preserving = preserving_max_bytes(entry)
    stats = entry.program.stats
    if max_scratch_bytes is not None:
        _cap(max_scratch_bytes)
    overrides = _limits(stats.ranks, max_scratch_bytes, rank_limits)
    rows = []
    chunks = stats.chunks_per_loop
    for rank, count in enumerate(stats.scratch_chunks):
        limit = overrides.get(rank, max_scratch_bytes)
        upper = stats.max_bytes
        if count:
            product = _NATIVE_MAX
            if limit is not None:
                product = min(product, (limit + 1) * chunks - 1)
            upper = min(upper, product // count)
        rows.append(
            RankCapacity(
                rank,
                count,
                limit,
                upper,
                _reserved_bytes(stats.max_bytes, count, chunks),
                _reserved_bytes(preserving, count, chunks),
            )
        )
    return EntryCapacity(
        entry.id, entry.sha256, stats.max_bytes, preserving, tuple(rows)
    )


CAPACITY_FORMAT = "commscheduler.catalog-capacity/v1"


def _peak(rows):
    # An overflowing registration has no usable native allocation.
    return None if None in rows else max(rows)


def _peaks(entries, attribute):
    return [
        _peak([getattr(item.by_rank[rank], attribute) for item in entries])
        for rank in range(len(entries[0].by_rank))
    ]


def _group_document(ranks, entries):
    before = _peaks(entries, "current_reserved_bytes")
    after = _peaks(entries, "preserving_reserved_bytes")
    saved = [
        old - new if old is not None and new is not None else None
        for old, new in zip(before, after, strict=True)
    ]
    return {
        "ranks": ranks,
        "fits": all(item.fits for item in entries),
        "current_bytes": before,
        "preserving_bytes": after,
        "saved_bytes": saved,
        "entries": [
            {
                "id": item.id,
                "sha256": item.sha256,
                "xml_max_bytes": item.xml_max_bytes,
                "preserving_max_bytes": item.preserving_max_bytes,
                "safe_max_bytes": item.safe_max_bytes,
                "fits": item.fits,
                "blocking_ranks": list(item.blocking_ranks),
                "by_rank": [asdict(row) for row in item.by_rank],
            }
            for item in entries
        ],
    }


def capacity_document(
    catalog: RuntimeCatalog,
    *,
    ranks: int | None = None,
    max_scratch_bytes: int | None = None,
    rank_limits: Mapping[int, int] | None = None,
) -> dict:
    """Summarize attainable savings across every program installed for each rank.

    The report compares the two rank-local peaks. Summing per-program savings
    would overstate the effect for programs sharing a single allocation.
    """
    if not isinstance(catalog, RuntimeCatalog):
        raise TypeError("capacity analysis requires a RuntimeCatalog")
    if ranks is not None:
        _integer(ranks, "communicator size", 1)
    if max_scratch_bytes is not None:
        _cap(max_scratch_bytes)
    limits = _limits(ranks, max_scratch_bytes, rank_limits)
    groups: dict[int, list[EntryCapacity]] = {}
    for entry in catalog.entries:
        size = entry.program.stats.ranks
        if ranks is None or ranks == size:
            advice = entry_capacity(
                entry, max_scratch_bytes=max_scratch_bytes, rank_limits=limits
            )
            groups.setdefault(size, []).append(advice)
    if ranks is not None and not groups:
        raise ValueError(f"catalog has no programs for {ranks} ranks")
    ordered = [_group_document(key, groups[key]) for key in sorted(groups)]
    return {
        "format": CAPACITY_FORMAT,
        "fits": all(group["fits"] for group in ordered),
        "communicators": ordered,
    }
