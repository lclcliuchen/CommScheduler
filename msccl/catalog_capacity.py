# Licensed under the MIT License.

"""Find the smallest native registration window that preserves catalog calls."""

from dataclasses import dataclass

from .catalog import CatalogEntry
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
