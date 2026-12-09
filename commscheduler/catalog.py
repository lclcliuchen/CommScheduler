# Licensed under the MIT License.

"""Verify and select local runtime XML programs by explicit message contracts."""

import re
from dataclasses import KW_ONLY, InitVar, dataclass, field, replace
from hashlib import sha256
from math import lcm
from pathlib import Path
from types import MappingProxyType

from .io import (
    _array,
    _decode_unique_json,
    _local_asset_parts,
    _read_local_file,
    _record,
    read_custom_collective,
)
from .model import CustomRequest, Topology, _integer
from .runtime_protocol import RuntimeProtocol, _runtime_protocol
from .runtime_reader import (
    MAX_XML_BYTES,
    RuntimeProgram,
    read_commscheduler_xml,
    validate_runtime_program,
)
from .scalars import DType, _element_bytes

CATALOG_FORMAT = "commscheduler.runtime-catalog/v2"
_MAX_MANIFEST_BYTES = 512 * 1024
_MAX_ASSET_BYTES = 16 * 1024 * 1024
_MAX_ENTRIES = 128
_MAX_MESSAGE_BYTES = (1 << 63) - 1
_SIGNED_SELECTION_LIMIT = 1 << 31
_SCALAR_WIDTHS = (1, 2, 4, 8)
_IDENTIFIER = re.compile(r"[a-z][a-z0-9_.-]{0,63}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_RANK_MULTIPLIED = {"allgather", "alltoall", "reduce_scatter"}
_COLLECTIVES = _RANK_MULTIPLIED | {"allreduce", "custom"}


def _scalar_width(value):
    if type(value) is not int or value not in _SCALAR_WIDTHS:
        raise ValueError("element_bytes must be 1, 2, 4, or 8")


def _signed_priority(value):
    if type(value) is not int or not -(1 << 31) <= value < 1 << 31:
        raise ValueError("catalog priority must be a signed 32-bit integer")


def _catalog_dtypes(value):
    if value is None:
        return None
    if not isinstance(value, (tuple, list)) or not value:
        raise ValueError("catalog dtypes must be a nonempty list")
    dtypes = tuple(DType(item) for item in value)
    if len(set(dtypes)) != len(dtypes):
        raise ValueError("catalog dtypes must be unique")
    return dtypes


def _multiplier(collective, ranks):
    return ranks if collective in _RANK_MULTIPLIED else 1


def _first_multiple(lower, upper, alignment):
    first = max(alignment, ((lower + alignment - 1) // alignment) * alignment)
    return first if first < upper else None


def _selector_upper_bytes(collective, width):
    if collective == "allgather":
        return _SIGNED_SELECTION_LIMIT
    if collective == "alltoall":
        return _MAX_MESSAGE_BYTES + 1
    return _SIGNED_SELECTION_LIMIT * width


@dataclass(frozen=True, slots=True)
class CatalogQuery:
    """Match an NCCL-style call count and scalar size without querying hardware."""

    collective: str
    ranks: int
    count: int
    element_bytes: int
    _: KW_ONLY
    inplace: bool = False
    request: CustomRequest | None = None
    topology: Topology | None = None
    protocol: RuntimeProtocol | str | None = None
    allow_input_writes: bool = False
    dtype: DType | str | None = None

    def __post_init__(self):
        if not isinstance(self.collective, str):
            raise ValueError("catalog collective must be text")
        collective = self.collective.replace("reduce-scatter", "reduce_scatter")
        if collective not in _COLLECTIVES:
            raise ValueError(f"unsupported catalog collective {collective!r}")
        object.__setattr__(self, "collective", collective)
        _integer(self.ranks, "rank count", 1)
        _integer(self.count, "call count", 1)
        _scalar_width(self.element_bytes)
        if self.dtype is not None:
            dtype = DType(self.dtype)
            _element_bytes(dtype, self.element_bytes)
            object.__setattr__(self, "dtype", dtype)
        if type(self.inplace) is not bool:
            raise ValueError("inplace must be a Boolean")
        if type(self.allow_input_writes) is not bool:
            raise TypeError("allow_input_writes must be a boolean")
        if self.protocol is not None:
            object.__setattr__(self, "protocol", _runtime_protocol(self.protocol))
        if self.message_bytes > _MAX_MESSAGE_BYTES:
            raise ValueError("message bytes exceed the signed runtime size range")
        if collective == "custom":
            if not isinstance(self.request, CustomRequest):
                raise ValueError("custom catalog queries require a CustomRequest")
            self.request.check_ranks(self.ranks)
        elif self.request is not None:
            raise ValueError("a CustomRequest only applies to custom catalog queries")
        if self.topology is not None and (
            not isinstance(self.topology, Topology) or self.topology.ranks != self.ranks
        ):
            raise ValueError("catalog query topology must match its rank count")

    @property
    def total_elements(self) -> int:
        return self.count * _multiplier(self.collective, self.ranks)

    @property
    def message_bytes(self) -> int:
        return self.total_elements * self.element_bytes

    @property
    def selection_unit(self) -> str:
        return "bytes" if self.collective == "allgather" else "elements"

    @property
    def selection_count(self) -> int:
        return (
            self.message_bytes
            if self.selection_unit == "bytes"
            else self.total_elements
        )


@dataclass(frozen=True, slots=True)
class CatalogEntry:
    """An XML program verified against its content digest, window and contract."""

    id: str
    asset: str
    sha256: str
    document: InitVar[bytes]
    priority: int = 0
    min_bytes: int | None = None
    max_bytes: int | None = None
    request: CustomRequest | None = None
    allow_input_writes: bool = False
    dtypes: tuple[DType | str, ...] | None = None
    program: RuntimeProgram = field(init=False, repr=False, compare=False)

    def __post_init__(self, document):
        if not isinstance(self.id, str) or _IDENTIFIER.fullmatch(self.id) is None:
            raise ValueError("invalid catalog entry id")
        _asset_parts(self.asset)
        _signed_priority(self.priority)
        if not isinstance(self.sha256, str) or _DIGEST.fullmatch(self.sha256) is None:
            raise ValueError("catalog sha256 must be 64 lowercase hexadecimal digits")
        if not isinstance(document, bytes) or len(document) > MAX_XML_BYTES:
            raise ValueError(
                "catalog XML must be bytes within the runtime XML size limit"
            )
        if sha256(document).hexdigest() != self.sha256:
            raise ValueError(f"catalog XML digest mismatch for {self.id!r}")
        object.__setattr__(self, "dtypes", _catalog_dtypes(self.dtypes))
        program = read_commscheduler_xml(document, allow_input_writes=self.allow_input_writes)
        validate_runtime_program(program, request=self.request)
        stats = program.stats
        if stats.collective == "alltoall":
            if stats.inplace:
                raise ValueError(
                    "in-place alltoall is unavailable in the pinned runtime"
                )
            if stats.name == "2D":
                raise ValueError(
                    "native 2D AllToAll bypasses the catalog XML instruction graph"
                )
        lower = stats.min_bytes if self.min_bytes is None else self.min_bytes
        upper = stats.max_bytes if self.max_bytes is None else self.max_bytes
        if (
            type(lower) is not int
            or type(upper) is not int
            or not stats.min_bytes <= lower < upper <= stats.max_bytes
        ):
            raise ValueError(
                f"catalog window for {self.id!r} must fit inside the XML byte window"
            )
        object.__setattr__(self, "min_bytes", lower)
        object.__setattr__(self, "max_bytes", upper)
        # The parser's rank layouts are frozen records with dictionary members.
        # Store private copies with read-only mappings for catalog lifetime.
        program = replace(
            program,
            _layouts=tuple(
                replace(layout, declared=MappingProxyType(dict(layout.declared)))
                for layout in program._layouts
            ),
        )
        object.__setattr__(self, "program", program)
        if self.dtypes is None:
            if not any(
                self.compatible_message_bytes(width) for width in _SCALAR_WIDTHS
            ):
                raise ValueError(
                    f"catalog entry {self.id!r} has an unreachable byte window"
                )
        else:
            for dtype in self.dtypes:
                width = _element_bytes(dtype, None)
                if self.first_compatible_bytes(width, dtype=dtype) is None:
                    raise ValueError(
                        f"catalog entry {self.id!r} has an unreachable byte window for {dtype}"
                    )

    def first_compatible_bytes(
        self, element_bytes: int, *, dtype: DType | str | None = None
    ) -> int | None:
        """Return the first positive aligned byte size for an eligible datatype."""
        return next(
            iter(self.compatible_message_bytes(element_bytes, dtype=dtype)), None
        )

    def compatible_message_bytes(
        self, element_bytes: int, *, dtype: DType | str | None = None
    ) -> range:
        """Return aligned message sizes without materializing individual calls.

        The range describes this entry in isolation, before priority, link
        availability and buffer permissions are applied. Sizes include the
        rank multiplier of a per-peer call count.
        """
        _scalar_width(element_bytes)
        if dtype is not None:
            dtype = DType(dtype)
            _element_bytes(dtype, element_bytes)
        if self.dtypes is not None and dtype not in self.dtypes:
            return range(0)
        stats = self.program.stats
        stride = lcm(_multiplier(stats.collective, stats.ranks), stats.chunks_per_loop)
        upper = self._selection_upper_bytes(element_bytes)
        step = stride * element_bytes
        first = _first_multiple(self.min_bytes, upper, step)
        return range(0) if first is None else range(first, upper, step)

    def _selection_upper_bytes(self, width):
        stats = self.program.stats
        return min(
            self.max_bytes,
            stats.supported_max_bytes,
            _selector_upper_bytes(stats.collective, width),
        )

    def _selection_ceiling(self):
        widest = (
            _SCALAR_WIDTHS[-1]
            if self.dtypes is None
            else max(_element_bytes(dtype, None) for dtype in self.dtypes)
        )
        return self._selection_upper_bytes(widest)


@dataclass(frozen=True, slots=True)
class CatalogMatch:
    """One catalog entry's compatibility and selection outcome for a query."""

    id: str
    compatible: bool
    selected: bool
    reasons: tuple[str, ...]


def _family(entry):
    stats = entry.program.stats
    return stats.collective, stats.ranks, stats.inplace, entry.request


def _overlap_widths(entry, peer):
    if entry.dtypes is None and peer.dtypes is None:
        return _SCALAR_WIDTHS
    if entry.dtypes is None:
        shared = peer.dtypes
    elif peer.dtypes is None:
        shared = entry.dtypes
    else:
        shared = set(entry.dtypes).intersection(peer.dtypes)
    return tuple(sorted({_element_bytes(dtype, None) for dtype in shared}))


def _check_conflicts(entries):
    families = {}
    for entry in entries:
        peers = families.setdefault((*_family(entry), entry.priority), [])
        here = entry.program.stats
        for peer in peers:
            there = peer.program.stats
            every = lcm(
                _multiplier(here.collective, here.ranks),
                here.chunks_per_loop,
                there.chunks_per_loop,
            )
            for width in _overlap_widths(entry, peer):
                first = _first_multiple(
                    max(entry.min_bytes, peer.min_bytes),
                    min(
                        entry._selection_upper_bytes(width),
                        peer._selection_upper_bytes(width),
                    ),
                    every * width,
                )
                if first is not None:
                    raise ValueError(
                        f"catalog entries {peer.id!r} and {entry.id!r} overlap at "
                        f"{first} bytes with equal priority"
                    )
        peers.append(entry)


def _incompatibilities(entry, query):
    program = entry.program.stats
    reasons = []
    if program.collective != query.collective:
        reasons.append("collective differs")
    if program.ranks != query.ranks:
        reasons.append("rank count differs")
    if program.inplace != query.inplace:
        reasons.append("buffer layout differs")
    if program.mutates_inputs and not query.allow_input_writes:
        reasons.append("program writes to its separate input buffer")
    if query.protocol is not None and program.protocol is not query.protocol:
        reasons.append("runtime protocol differs")
    if entry.dtypes is not None and query.dtype not in entry.dtypes:
        reasons.append(
            "program requires a datatype"
            if query.dtype is None
            else f"program does not support {query.dtype}"
        )
    if entry.request != query.request:
        reasons.append("custom provenance contract differs")
    if not entry.min_bytes <= query.message_bytes < entry.max_bytes:
        reasons.append("message bytes are outside the half-open window")
    elif query.message_bytes >= program.supported_max_bytes:
        reasons.append("message exceeds the protocol's grid iteration limit")
    elif (
        program.collective == query.collective
        and query.message_bytes
        >= _selector_upper_bytes(program.collective, query.element_bytes)
    ):
        reasons.append(
            f"total call {query.selection_unit} exceed the selector's signed integer range"
        )
    if query.total_elements % program.chunks_per_loop:
        reasons.append("total elements do not divide evenly into loop chunks")
    if query.topology is not None:
        links = {(link.source, link.target) for link in query.topology.links}
        missing = sorted({(src, dst) for _, src, dst, _ in program.traffic} - links)
        if missing:
            pairs = ", ".join(f"{src}->{dst}" for src, dst in missing)
            reasons.append(f"required directed links are missing: {pairs}")
    return tuple(reasons)


@dataclass(frozen=True, slots=True)
class RuntimeCatalog:
    """An immutable catalog in descending priority with deterministic diagnostics."""

    entries: tuple[CatalogEntry, ...]

    def __post_init__(self):
        entries = tuple(self.entries)
        if len(entries) > _MAX_ENTRIES:
            raise ValueError(f"catalog supports at most {_MAX_ENTRIES} entries")
        if any(not isinstance(entry, CatalogEntry) for entry in entries):
            raise ValueError("catalog requires validated CatalogEntry records")
        if len({entry.id for entry in entries}) != len(entries):
            raise ValueError("catalog entry ids must be unique")
        entries = tuple(sorted(entries, key=lambda entry: (-entry.priority, entry.id)))
        _check_conflicts(entries)
        object.__setattr__(self, "entries", entries)

    def select(self, query: CatalogQuery) -> CatalogEntry | None:
        """Select the highest-priority compatible program."""
        if not isinstance(query, CatalogQuery):
            raise ValueError("selection requires a CatalogQuery")
        return next(
            (entry for entry in self.entries if not _incompatibilities(entry, query)),
            None,
        )

    def inspect(self, query: CatalogQuery) -> tuple[CatalogMatch, ...]:
        """Explain every rejected or lower-priority candidate in catalog order."""
        if not isinstance(query, CatalogQuery):
            raise ValueError("inspection requires a CatalogQuery")
        matches = []
        selected = None
        for entry in self.entries:
            reasons = _incompatibilities(entry, query)
            if reasons:
                matches.append(CatalogMatch(entry.id, False, False, reasons))
            elif selected is None:
                selected = entry.id
                matches.append(CatalogMatch(entry.id, True, True, ()))
            else:
                matches.append(
                    CatalogMatch(
                        entry.id,
                        True,
                        False,
                        (f"selected higher-priority entry {selected!r}",),
                    )
                )
        return tuple(matches)


def _asset_parts(asset):
    return _local_asset_parts(asset, ".xml", "catalog XML asset")


def load_runtime_catalog(path: str | Path) -> RuntimeCatalog:
    """Read a local manifest and verify each relative XML asset before selection."""
    return _load_catalog(path, documents=None)


def _load_catalog(path, *, documents):
    """Optionally retain the exact verified XML per ID for a subsequent export."""
    manifest = Path(path).resolve()
    raw = _read_local_file(manifest, _MAX_MANIFEST_BYTES, "catalog file")
    data = _decode_unique_json(raw, "catalog")
    spec = _record(data, "runtime catalog", ("format", "entries"))
    if spec["format"] != CATALOG_FORMAT:
        raise ValueError(f"expected catalog format {CATALOG_FORMAT}")
    entries = _array(spec["entries"], "catalog entries")
    if len(entries) > _MAX_ENTRIES:
        raise ValueError(f"catalog supports at most {_MAX_ENTRIES} entries")

    loaded = []
    total_bytes = 0
    for value in entries:
        entry = _record(
            value,
            "catalog entry",
            ("id", "xml", "sha256"),
            (
                "priority",
                "min_bytes",
                "max_bytes",
                "request",
                "allow_input_writes",
                "dtypes",
            ),
        )
        asset = manifest.parent.joinpath(*_asset_parts(entry["xml"])).resolve()
        if not asset.is_relative_to(manifest.parent):
            raise ValueError("catalog XML asset escapes the manifest directory")
        document = _read_local_file(asset, MAX_XML_BYTES, "catalog file")
        total_bytes += len(document)
        if total_bytes > _MAX_ASSET_BYTES:
            raise ValueError("catalog XML assets exceed the total byte limit")
        contract = (
            read_custom_collective(entry["request"]) if "request" in entry else None
        )
        loaded.append(
            CatalogEntry(
                entry["id"],
                entry["xml"],
                entry["sha256"],
                document,
                priority=entry.get("priority", 0),
                min_bytes=entry.get("min_bytes"),
                max_bytes=entry.get("max_bytes"),
                request=contract,
                allow_input_writes=entry.get("allow_input_writes", False),
                dtypes=tuple(_array(entry["dtypes"], "catalog dtypes"))
                if "dtypes" in entry
                else None,
            )
        )
        if documents is not None:
            documents[entry["id"]] = document
    return RuntimeCatalog(tuple(loaded))
