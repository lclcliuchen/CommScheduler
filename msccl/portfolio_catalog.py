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
    _multiplier,
)
from .cost_portfolio import CostPortfolio, validate_cost_portfolio
from .io import custom_collective_document
from .model import CustomRequest
from .performance import DEFAULT_COST_WORK_ITEMS
from .runtime_xml import export_msccl_xml


def export_cost_portfolio_catalog(
    portfolio: CostPortfolio,
    *,
    channels: int = 1,
    max_work_items: int = DEFAULT_COST_WORK_ITEMS,
) -> tuple[dict, dict[str, bytes]]:
    """Return a local XML catalog manifest and its relative XML assets.

    Queries use the portfolio's declared element width. Each verified entry
    matches a single byte size. All points must have a proven, XML-capable plan.
    """
    validate_cost_portfolio(portfolio, max_work_items=max_work_items)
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
        xml = export_msccl_xml(plan, channels=channels, max_bytes=message + 1).encode()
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
        )
        kind = entry.program.stats.collective
        ranks = plan.topology.ranks
        count = message // (portfolio.element_bytes * _multiplier(kind, ranks))
        queries.append(
            CatalogQuery(
                kind,
                ranks,
                count,
                portfolio.element_bytes,
                request=custom,
                topology=plan.topology,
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
        manifest["entries"].append(row)
    catalog = RuntimeCatalog(tuple(entries))
    for entry, query in zip(entries, queries, strict=True):
        if catalog.select(query) is not entry:
            raise ValueError(
                f"runtime catalog cannot select the plan at {query.message_bytes} bytes"
            )
    if len(json.dumps(manifest, indent=2).encode()) + 1 > _MAX_MANIFEST_BYTES:
        raise ValueError("cost portfolio manifest exceeds the catalog byte limit")
    return manifest, assets
