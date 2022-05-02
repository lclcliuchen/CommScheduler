# Licensed under the MIT License.

"""Inspect native scratch reservations for verified runtime catalogs."""

from dataclasses import dataclass

from .catalog import CatalogEntry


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
