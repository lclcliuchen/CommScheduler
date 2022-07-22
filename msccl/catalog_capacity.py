# Licensed under the MIT License.

"""Find the smallest native registration window that preserves catalog calls."""

from collections.abc import Mapping
from dataclasses import dataclass

from .catalog import CatalogEntry
from .catalog_memory import _cap, _limits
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
