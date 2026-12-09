# Licensed under the MIT License.

"""Export an exact-size local runtime catalog from a verified portfolio."""

import json
from hashlib import sha256

from .catalog import (
    _MAX_ASSET_BYTES,
    _MAX_MANIFEST_BYTES,
    CATALOG_FORMAT,
    CatalogEntry,
    CatalogQuery,
    RuntimeCatalog,
    _catalog_dtypes,
    _multiplier,
)
from .cost_portfolio import CostPortfolio, validate_cost_portfolio
from .io import custom_collective_document
from .model import CustomRequest
from .performance import DEFAULT_COST_WORK_ITEMS
from .runtime_xml import export_commscheduler_xml
from .scalars import DType, _element_bytes
from .scratch import ScratchAllocationError


def export_cost_portfolio_catalog(
    portfolio: CostPortfolio,
    *,
    channels: int = 1,
    dtypes: tuple[DType | str, ...] | None = None,
    max_work_items: int = DEFAULT_COST_WORK_ITEMS,
    reuse_scratch: bool = False,
    exact_scratch: bool = False,
    max_scratch_slots: int | None = None,
    max_scratch_bytes: int | None = None,
    scratch_timeout_ms: int | None = None,
) -> tuple[dict, dict[str, bytes]]:
    """Return a local XML catalog manifest and its relative XML assets.

    Queries use the portfolio's declared element width. Each verified entry
    matches a single byte size. All points must have a proven, XML-capable plan.
    Datatype qualifiers must match the portfolio's element width.
    Scratch limits apply to each rank and entry at that entry's XML window.
    Exact scratch search uses a separate time budget for each emitted program.
    """
    validate_cost_portfolio(portfolio, max_work_items=max_work_items)
    dtypes = _catalog_dtypes(dtypes)
    call_types = (None,) if dtypes is None else dtypes
    for dtype in call_types:
        _element_bytes(dtype, portfolio.element_bytes)
    plans = dict(portfolio.plans)
    assets = {}
    manifest = {"format": CATALOG_FORMAT, "entries": []}
    entries, queries = [], []
    total = 0
    for point in portfolio.points:
        message = point.message_bytes
        if point.status != "optimal":
            raise ValueError(
                f"catalog export requires a proven plan at {message} bytes"
            )
        plan = plans[point.plan_id]
        identity = f"message-{message}"
        filename = f"{identity}.xml"
        custom = plan.request if isinstance(plan.request, CustomRequest) else None
        try:
            xml = export_commscheduler_xml(
                plan,
                channels=channels,
                max_bytes=message + 1,
                reuse_scratch=reuse_scratch,
                exact_scratch=exact_scratch,
                max_scratch_slots=max_scratch_slots,
                max_scratch_bytes=max_scratch_bytes,
                scratch_timeout_ms=scratch_timeout_ms,
            ).encode()
        except ScratchAllocationError as error:
            raise ScratchAllocationError(
                error.reason,
                f"runtime catalog entry at {message} bytes failed. {error}",
            ) from error
        except ValueError as error:
            raise ValueError(
                f"runtime catalog entry at {message} bytes failed. {error}"
            ) from error
        total += len(xml)
        if total > _MAX_ASSET_BYTES:
            raise ValueError("cost portfolio XML assets exceed the catalog byte limit")
        digest = sha256(xml).hexdigest()
        entry = CatalogEntry(
            identity,
            filename,
            digest,
            xml,
            min_bytes=message,
            max_bytes=message + 1,
            request=custom,
            dtypes=dtypes,
        )
        kind = entry.program.stats.collective
        ranks = plan.topology.ranks
        count = message // (portfolio.element_bytes * _multiplier(kind, ranks))
        for dtype in call_types:
            queries.append(
                (
                    entry,
                    CatalogQuery(
                        kind,
                        ranks,
                        count,
                        portfolio.element_bytes,
                        request=custom,
                        topology=plan.topology,
                        dtype=dtype,
                    ),
                )
            )
        entries.append(entry)
        assets[filename] = xml
        row = {
            "id": identity,
            "xml": filename,
            "sha256": digest,
            "min_bytes": message,
            "max_bytes": message + 1,
        }
        if custom is not None:
            row["request"] = custom_collective_document(custom)
        if dtypes is not None:
            row["dtypes"] = [dtype.value for dtype in dtypes]
        manifest["entries"].append(row)
    catalog = RuntimeCatalog(tuple(entries))
    for entry, query in queries:
        if catalog.select(query) is not entry:
            raise ValueError(
                f"runtime catalog cannot select the plan at {query.message_bytes} bytes"
            )
    if len(json.dumps(manifest, indent=2).encode()) + 1 > _MAX_MANIFEST_BYTES:
        raise ValueError("cost portfolio manifest exceeds the catalog byte limit")
    return manifest, assets
