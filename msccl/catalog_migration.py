# Licensed under the MIT License.

"""Move a verified runtime catalog to an equivalent named fabric."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType

from .catalog import (
    _MAX_ASSET_BYTES,
    _MAX_MANIFEST_BYTES,
    CATALOG_FORMAT,
    CatalogQuery,
    RuntimeCatalog,
    _load_catalog,
)
from .catalog_capacity import message_spans
from .catalog_compaction import (
    _manifest_bytes,
    _manifest_row,
    _write_catalog_deployment,
)
from .fabric_topology import ComposedFabric, RankLocation
from .isomorphism import (
    _inverse_rank_mapping,
    _relabel_custom_request,
    relabel_topology,
)
from .runtime_migration import RuntimeRankMigration, _fabric_xml_mapping, _relabel_xml


@dataclass(frozen=True, slots=True)
class RuntimeCatalogMigration:
    """Destination catalog with an input and output adapter for each entry ID."""

    catalog: RuntimeCatalog
    source_to_target: tuple[int, ...]
    programs: Mapping[str, RuntimeRankMigration]

    @property
    def target_to_source(self) -> tuple[int, ...]:
        return _inverse_rank_mapping(self.source_to_target)

    def remap_query(self, query: CatalogQuery) -> CatalogQuery:
        """Convert a source call's custom contract and link filter to target ranks."""
        if not isinstance(query, CatalogQuery):
            raise TypeError("catalog rank migration requires a CatalogQuery")
        mapping = self.source_to_target
        if query.ranks != len(mapping):
            raise ValueError("query rank count differs from the relocated catalog")
        request = (
            _relabel_custom_request(query.request, mapping)
            if query.request is not None
            else None
        )
        topology = (
            relabel_topology(query.topology, mapping)
            if query.topology is not None
            else None
        )
        return replace(query, request=request, topology=topology)

    def write(self, directory: str | Path) -> Path:
        """Publish a standalone catalog in a new directory, with its manifest last."""
        assets = {}
        for entry in self.catalog.entries:
            document = self.programs[entry.id].xml.encode("utf-8")
            digest = sha256(document).hexdigest()
            if entry.sha256 != digest or entry.asset != f"program-{digest}.xml":
                raise ValueError(f"catalog XML digest mismatch for {entry.id!r}")
            assets[entry.asset] = document
        manifest = {
            "format": CATALOG_FORMAT,
            "entries": [_manifest_row(entry) for entry in self.catalog.entries],
        }
        if len(_manifest_bytes(manifest)) > _MAX_MANIFEST_BYTES:
            raise ValueError("relocated manifest exceeds the catalog byte limit")
        return _write_catalog_deployment(manifest, assets, directory)


def _check_preserved_entry(original, entry, migration):
    before, after = original.program.stats, entry.program.stats
    mapping = migration.source_to_target
    order = migration.target_to_source
    expected = replace(
        before,
        input_chunks=tuple(before.input_chunks[rank] for rank in order),
        output_chunks=tuple(before.output_chunks[rank] for rank in order),
        scratch_chunks=tuple(before.scratch_chunks[rank] for rank in order),
        threadblocks=tuple(before.threadblocks[rank] for rank in order),
        instructions=(
            after.instructions
            if migration.split_instructions
            else tuple(before.instructions[rank] for rank in order)
        ),
        traffic=tuple(
            sorted(
                (channel, mapping[source], mapping[target], chunks)
                for channel, source, target, chunks in before.traffic
            )
        ),
    )
    if after != expected:
        raise ValueError(
            "relocation changed runtime metadata beyond rank or batch order"
        )
    if message_spans(entry) != message_spans(original):
        raise ValueError("relocation changed the set of eligible message sizes")


def migrate_fabric_catalog(
    path: str | Path,
    source: ComposedFabric,
    target: ComposedFabric,
    *,
    replacements: Iterable[tuple[RankLocation, RankLocation]] = (),
    split_batches: bool = False,
    split_crossings: bool = False,
) -> RuntimeCatalogMigration:
    """Verify and move every catalog entry before publishing any files.

    Both fabric documents must describe the same communicator and equivalent
    directed link and shared-group constraints under the device mapping.
    Catalog priorities, datatypes, windows and input-write permissions are
    retained. Custom provenance is expressed in the destination rank order.
    """
    mapping = _fabric_xml_mapping(source, target, replacements)
    documents = {}
    original = _load_catalog(path, documents=documents)
    if not original.entries:
        raise ValueError("catalog relocation requires at least one entry")
    entries, programs = [], {}
    total_bytes = 0
    for entry in original.entries:
        try:
            migration = _relabel_xml(
                documents[entry.id],
                mapping,
                entry.request,
                entry.allow_input_writes,
                split_batches,
                split_crossings,
                source.topology,
            )
            document = migration.xml.encode("utf-8")
            total_bytes += len(document)
            if total_bytes > _MAX_ASSET_BYTES:
                raise ValueError("relocated XML exceeds the catalog byte limit")
            digest = sha256(document).hexdigest()
            moved = replace(
                entry,
                asset=f"program-{digest}.xml",
                sha256=digest,
                document=document,
                request=migration.request,
            )
            _check_preserved_entry(entry, moved, migration)
        except ValueError as error:
            raise ValueError(f"catalog entry {entry.id!r}: {error}") from error
        entries.append(moved)
        programs[entry.id] = migration
    return RuntimeCatalogMigration(
        RuntimeCatalog(tuple(entries)), mapping, MappingProxyType(programs)
    )
