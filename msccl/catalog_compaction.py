# Licensed under the MIT License.

"""Build a new registration catalog with unchanged eligible messages."""

import json
import os
from collections.abc import Mapping
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as XML

from .catalog import (
    _MAX_ASSET_BYTES,
    _MAX_MANIFEST_BYTES,
    CATALOG_FORMAT,
    CatalogEntry,
    RuntimeCatalog,
    _load_catalog,
)
from .catalog_capacity import entry_capacity, message_spans
from .catalog_memory import catalog_scratch
from .io import custom_collective_document
from .runtime_reader import _parse_xml


def _compact_entry(entry, document):
    if sha256(document).hexdigest() != entry.sha256:
        raise ValueError(f"catalog XML digest mismatch for {entry.id!r}")
    decision = entry_capacity(entry)
    if not decision.fits:
        raise ValueError(f"native scratch overflow prevents compacting {entry.id!r}")
    upper = decision.preserving_max_bytes
    if upper != decision.xml_max_bytes:
        root = _parse_xml(document)
        root.set("maxBytes", str(upper))
        document = XML.tostring(root, encoding="utf-8") + b"\n"
    digest = sha256(document).hexdigest()
    # A shared input asset can require distinct maxima under different manifests.
    filename = f"program-{digest}.xml"
    compact = CatalogEntry(
        entry.id,
        filename,
        digest,
        document,
        priority=entry.priority,
        min_bytes=entry.min_bytes,
        max_bytes=upper,
        request=entry.request,
        allow_input_writes=entry.allow_input_writes,
        dtypes=entry.dtypes,
    )
    if compact.program.stats != replace(entry.program.stats, max_bytes=upper):
        raise ValueError(f"runtime program metadata changed for {entry.id!r}")
    if message_spans(compact) != message_spans(entry):
        raise ValueError(f"eligible call sizes changed for {entry.id!r}")
    return compact, document


def _manifest_row(entry):
    row = {
        "id": entry.id,
        "xml": entry.asset,
        "sha256": entry.sha256,
        "priority": entry.priority,
        "min_bytes": entry.min_bytes,
        "max_bytes": entry.max_bytes,
    }
    if entry.request is not None:
        row["request"] = custom_collective_document(entry.request)
    if entry.allow_input_writes:
        row["allow_input_writes"] = True
    if entry.dtypes is not None:
        row["dtypes"] = [dtype.value for dtype in entry.dtypes]
    return row


def _manifest_bytes(manifest):
    return (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")


def export_compact_catalog(
    path: str | Path,
    *,
    max_scratch_bytes: int | None = None,
    rank_limits: Mapping[int, int] | None = None,
) -> tuple[dict, dict[str, bytes]]:
    """Reprice a verified local catalog, preserving every scalar and call.

    The returned manifest names only the returned XML assets. No files are
    written. Per-rank limits are unambiguous only for a single rank count.
    A budget that would discard eligible calls fails the whole export.
    """
    documents = {}
    catalog = _load_catalog(path, documents=documents)
    entries = []
    assets = {}
    total_bytes = 0
    for original in catalog.entries:
        entry, payload = _compact_entry(original, documents[original.id])
        # Loading a catalog charges every reference, including shared XML.
        total_bytes += len(payload)
        if total_bytes > _MAX_ASSET_BYTES:
            raise ValueError("compacted XML exceeds the catalog byte limit")
        assets[entry.asset] = payload
        entries.append(entry)
    compact = RuntimeCatalog(tuple(entries))
    ranks = None
    if rank_limits is not None:
        sizes = {entry.program.stats.ranks for entry in entries}
        if len(sizes) != 1:
            raise ValueError("rank limits require one communicator size")
        ranks = sizes.pop()
    groups = catalog_scratch(
        compact,
        ranks=ranks,
        max_scratch_bytes=max_scratch_bytes,
        rank_limits=rank_limits,
    )
    for group in groups:
        for row in group.by_rank:
            if row.excess_bytes:
                raise ValueError(
                    f"{group.ranks}-rank communicator rank {row.rank} needs "
                    f"{row.reserved_bytes} scratch bytes to preserve all calls "
                    f"(limit {row.limit_bytes})"
                )
    manifest = {
        "format": CATALOG_FORMAT,
        "entries": [_manifest_row(entry) for entry in compact.entries],
    }
    if len(_manifest_bytes(manifest)) > _MAX_MANIFEST_BYTES:
        raise ValueError("compacted manifest exceeds the catalog byte limit")
    return manifest, assets


def write_compact_catalog(
    path: str | Path,
    directory: str | Path,
    *,
    max_scratch_bytes: int | None = None,
    rank_limits: Mapping[int, int] | None = None,
) -> Path:
    """Write verified XML files and then the manifest in a new directory.

    Existing directories are never reused. Ordinary write failures remove
    only files opened by this call. After a process interruption, the absence
    of catalog.json identifies a directory whose assets are incomplete.
    """
    manifest, assets = export_compact_catalog(
        path, max_scratch_bytes=max_scratch_bytes, rank_limits=rank_limits
    )
    return _write_catalog_deployment(manifest, assets, directory)


def _write_catalog_deployment(manifest, assets, directory):
    return _write_xml_bundle(
        directory, assets, "catalog.json", _manifest_bytes(manifest)
    )


def _write_xml_bundle(directory, assets, name, document):
    root = Path(directory)
    root.mkdir(mode=0o700)
    written = {}

    def write(name, payload):
        target = root / name
        with target.open("xb") as stream:
            written[target] = os.fstat(stream.fileno())
            if stream.write(payload) != len(payload):
                raise OSError(f"incomplete write to {name}")
        return target

    try:
        for asset, xml in sorted(assets.items()):
            write(asset, xml)
        final = root / name
        ready = write(final.with_suffix(".pending").name, document)
        final.hardlink_to(ready)
        written[final] = written[ready]
        ready.unlink()
        return final
    except BaseException as error:
        for target in reversed(written):
            try:
                if os.path.samestat(written[target], target.lstat()):
                    target.unlink()
            except FileNotFoundError:
                pass
            except OSError as cleanup:
                error.add_note(f"Could not remove {target.name}: {cleanup}")
        try:
            root.rmdir()
        except OSError:
            # Leave third-party files alone and report the original failure.
            pass
        raise
