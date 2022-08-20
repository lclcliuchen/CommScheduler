# Licensed under the MIT License.

"""Build a new registration catalog with unchanged eligible messages."""

from dataclasses import replace
from hashlib import sha256
from xml.etree import ElementTree as XML

from .catalog import CatalogEntry
from .catalog_capacity import entry_capacity, message_spans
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
