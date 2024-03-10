# Licensed under the MIT License.

"""Publish verified stock registrations for the pinned MSCCL host loader."""

from collections import Counter
from dataclasses import dataclass
from math import lcm
from pathlib import Path
from xml.etree import ElementTree as XML

from .catalog import (
    _SCALAR_WIDTHS,
    _SIGNED_SELECTION_LIMIT,
    _first_multiple,
    _load_catalog,
)
from .catalog_capacity import preserving_max_bytes
from .catalog_compaction import _write_xml_bundle
from .catalog_memory import entry_scratch
from .io import _read_local_file
from .runtime_protocol import RuntimeProtocol
from .runtime_reader import MAX_XML_BYTES

# microsoft/msccl ed4d30a, src/include/msccl.h and src/graph/xml.h.
_NATIVE_ALGORITHMS_PER_COMMUNICATOR = 4
_NATIVE_ATTRIBUTE_BYTES = 255


@dataclass(frozen=True, slots=True)
class NativeRegistration:
    """One ordered stock registration and its content-addressed XML asset."""

    id: str
    asset: str
    sha256: str
    collective: str
    ranks: int
    protocol: RuntimeProtocol
    inplace: bool
    min_bytes: int
    max_bytes: int
    scratch_bytes: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class NativeConfig:
    """Published configuration for the `MSCCL_CONFIG` environment variable."""

    path: Path
    registrations: tuple[NativeRegistration, ...]


def _registration(entry):
    stats = entry.program.stats
    if entry.dtypes is not None:
        raise ValueError(
            f"entry {entry.id!r} requires a datatype filter unavailable in MSCCL_CONFIG"
        )
    if entry.request is not None:
        raise ValueError(
            f"entry {entry.id!r} requires a custom buffer contract unavailable in MSCCL_CONFIG"
        )
    if stats.mutates_inputs:
        raise ValueError(f"entry {entry.id!r} requires separate input-buffer writes")
    upper = preserving_max_bytes(entry)
    # The stock reduction selector narrows total elements to int. A byte
    # window above this limit could admit an overflowing one-byte call.
    if (
        stats.collective in {"allreduce", "reduce_scatter"}
        and upper > _SIGNED_SELECTION_LIMIT
    ):
        raise ValueError(
            f"entry {entry.id!r} cannot preserve its byte window across native scalar widths"
        )
    if stats.collective == "allgather":
        _check_allgather_alignment(entry, upper)
    return NativeRegistration(
        id=entry.id,
        asset=f"program-{entry.sha256}.xml",
        sha256=entry.sha256,
        collective=stats.collective,
        ranks=stats.ranks,
        protocol=stats.protocol,
        inplace=stats.inplace,
        min_bytes=entry.min_bytes,
        max_bytes=upper,
        scratch_bytes=entry_scratch(entry).reserved_bytes,
    )


def _check_allgather_alignment(entry, upper):
    stats = entry.program.stats
    for width in _SCALAR_WIDTHS:
        # ArgsCheck converts AllGather to bytes before testing loop divisibility.
        stride = lcm(stats.ranks * width, stats.chunks_per_loop)
        lower = _first_multiple(entry.min_bytes, upper, stride)
        admitted = range(0) if lower is None else range(lower, upper, stride)
        if admitted != entry.compatible_message_bytes(width):
            raise ValueError(
                f"entry {entry.id!r} would admit unaligned scalar chunks at native AllGather width {width}"
            )


def _native_path(path):
    text = str(path)
    if len(text.encode("utf-8")) > _NATIVE_ATTRIBUTE_BYTES:
        raise ValueError(
            f"native XML asset paths support at most {_NATIVE_ATTRIBUTE_BYTES} UTF-8 bytes"
        )
    # The native XML reader passes raw attribute bytes to fopen.
    if any(character in '"&<>' or ord(character) < 32 for character in text):
        raise ValueError("native XML asset paths cannot contain escaped XML characters")
    return text


def write_native_config(path: str | Path, directory: str | Path) -> NativeConfig:
    """Publish a checked native configuration and its verified assets together.

    The native loader reads absolute asset paths. Use a destination path
    that every participating process can access. Registration order mirrors
    catalog priority. Windows retain exactly the catalog's aligned call
    sizes under the enabled stock protocol and matching communicator layout.
    """
    requested = Path(directory)
    target = requested.parent.resolve() / requested.name
    registrations, assets, xml = _native_config_contents(path, target)
    config = _write_xml_bundle(target, assets, "msccl-config.xml", xml)
    return NativeConfig(config, registrations)


def verify_native_config(path: str | Path, config: str | Path) -> NativeConfig:
    """Confirm that a deployed descriptor and all local assets match a catalog."""
    queried = Path(config)
    directory = queried.parent.resolve()
    descriptor = _deployment_file(directory, queried.name)
    registrations, assets, xml = _native_config_contents(path, directory)
    if _read_local_file(descriptor, MAX_XML_BYTES, "native configuration") != xml:
        raise ValueError(
            "native configuration differs from the catalog and deployment directory"
        )
    for asset, original in assets.items():
        document = _deployment_file(directory, asset)
        if _read_local_file(document, MAX_XML_BYTES, "native XML asset") != original:
            raise ValueError(
                f"native XML asset {asset!r} differs from its catalog digest"
            )
    return NativeConfig(descriptor, registrations)


def _deployment_file(directory, name):
    path = directory / name
    if path.resolve().parent != directory:
        raise ValueError(f"native deployment file {name!r} escapes its directory")
    return path


def _native_config_contents(path, target):
    documents = {}
    catalog = _load_catalog(path, documents=documents)
    if not catalog.entries:
        raise ValueError("native configuration requires at least one catalog entry")
    counts = Counter(entry.program.stats.ranks for entry in catalog.entries)
    for ranks, count in sorted(counts.items()):
        if count > _NATIVE_ALGORITHMS_PER_COMMUNICATOR:
            raise ValueError(
                f"native configuration supports at most {_NATIVE_ALGORITHMS_PER_COMMUNICATOR} entries for {ranks} ranks"
            )

    root = XML.Element("msccl_algos")
    registrations = tuple(_registration(entry) for entry in catalog.entries)
    assets = {}
    for entry in registrations:
        XML.SubElement(
            root,
            "load",
            {
                "path": _native_path(target / entry.asset),
                "minbytes": str(entry.min_bytes),
                "maxbytes": str(entry.max_bytes),
                "proto": entry.protocol.value,
            },
        )
        assets[entry.asset] = documents[entry.id]
    XML.indent(root, space="  ")
    return registrations, assets, XML.tostring(root, encoding="utf-8") + b"\n"
