# Licensed under the MIT License.

"""Construct named collective contracts from input-slot provenance."""

from collections.abc import Sequence
from dataclasses import replace
from enum import StrEnum

from .check import validate
from .model import Collective, CustomRequest, Plan, Request, Slot, _integer

MAX_STOCK_WORK_ITEMS = 100_000


class StockCollective(StrEnum):
    REDUCE = "reduce"
    GATHER = "gather"
    SCATTER = "scatter"
    SCAN = "scan"
    MULTIROOT_BROADCAST = "multiroot-broadcast"
    MULTIROOT_GATHER = "multiroot-gather"
    MULTIROOT_SCATTER = "multiroot-scatter"


_ROOTED = {StockCollective.REDUCE, StockCollective.GATHER, StockCollective.SCATTER}


def _selected_roots(kind, root, roots):
    if kind is StockCollective.SCAN:
        if root is not None or roots is not None:
            raise ValueError("scan requires rank order without a root selection")
        return ()
    if kind in _ROOTED:
        if root is None or roots is not None:
            raise ValueError(f"{kind} requires one root rank")
        return (root,)
    if (
        root is not None
        or not isinstance(roots, Sequence)
        or isinstance(roots, (str, bytes, bytearray))
        or not roots
    ):
        raise ValueError(f"{kind} requires a nonempty ordered sequence of root ranks")
    return roots


def _check_extent(kind, ranks, chunks, width):
    if kind is StockCollective.SCAN:
        items = ranks + chunks * (2 * ranks + ranks * (ranks + 1) // 2)
    elif kind in (StockCollective.REDUCE, StockCollective.MULTIROOT_BROADCAST):
        items = ranks + width * (2 * ranks + 1)
    else:
        items = ranks + 3 * ranks * width
    if items > MAX_STOCK_WORK_ITEMS:
        raise ValueError(
            f"stock collective layout exceeds {MAX_STOCK_WORK_ITEMS} work items"
        )


def _sum_request(kind, ranks, chunks, selected):
    columns = tuple(
        tuple(Slot(rank, chunk) for rank in range(ranks)) for chunk in range(chunks)
    )
    if kind is StockCollective.SCAN:
        outputs = tuple(
            tuple(column[: rank + 1] for column in columns) for rank in range(ranks)
        )
    else:
        root = selected[0]
        outputs = tuple(columns if rank == root else () for rank in range(ranks))
    return CustomRequest((chunks,) * ranks, outputs)


def _root_lanes(ranks, selected):
    by_rank = [[] for _ in range(ranks)]
    packed = []
    for lane, rank in enumerate(selected):
        packed.append((rank, len(by_rank[rank])))
        by_rank[rank].append(lane)
    return by_rank, packed


def _gather_request(ranks, chunks, width, by_rank):
    outputs = tuple(
        tuple(
            (Slot(source, lane * chunks + chunk),)
            for source in range(ranks)
            for lane in lanes
            for chunk in range(chunks)
        )
        if lanes
        else ()
        for lanes in by_rank
    )
    return CustomRequest((width,) * ranks, outputs)


def _scatter_request(ranks, chunks, by_rank, packed):
    lanes_per_rank = tuple(map(len, by_rank))
    counts = tuple(ranks * lanes * chunks for lanes in lanes_per_rank)
    outputs = tuple(
        tuple(
            (Slot(root, (target * lanes_per_rank[root] + lane) * chunks + chunk),)
            for root, lane in packed
            for chunk in range(chunks)
        )
        for target in range(ranks)
    )
    return CustomRequest(counts, outputs)


def stock_request(
    collective: StockCollective | str,
    ranks: int,
    chunks: int = 1,
    *,
    root: int | None = None,
    roots: Sequence[int] | None = None,
) -> CustomRequest:
    """Return a stock collective as a validated v2 custom request.

    The chunk count is per lane, with one lane for a single-root collective.
    Gather outputs are ordered by source rank, then root lane and chunk.
    Scatter inputs use destination rank in the same ordering. Multiroot
    requests follow the supplied lane order and pack each root's own lanes
    consecutively within each peer. Repeated roots own distinct lanes.
    Scan is an inclusive sum over input ranks zero through the output rank.
    """
    try:
        kind = StockCollective(collective)
    except ValueError as error:
        raise ValueError(f"unsupported stock collective {collective!r}") from error
    _integer(ranks, "rank count", 1)
    _integer(chunks, "chunk count", 1)
    selection = _selected_roots(kind, root, roots)
    try:
        width = len(selection) * chunks
    except OverflowError as error:
        raise ValueError(
            f"stock collective layout exceeds {MAX_STOCK_WORK_ITEMS} work items"
        ) from error
    _check_extent(kind, ranks, chunks, width)
    selected = tuple(selection)
    for rank in selected:
        _integer(rank, "root rank", 0)
        if rank >= ranks:
            raise ValueError(f"root rank {rank} is outside the {ranks}-rank collective")

    if kind in (StockCollective.REDUCE, StockCollective.SCAN):
        return _sum_request(kind, ranks, chunks, selected)

    by_rank, packed = _root_lanes(ranks, selected)
    if kind in (StockCollective.GATHER, StockCollective.MULTIROOT_GATHER):
        return _gather_request(ranks, chunks, width, by_rank)
    if kind in (StockCollective.SCATTER, StockCollective.MULTIROOT_SCATTER):
        return _scatter_request(ranks, chunks, by_rank, packed)

    counts = tuple(len(lanes) * chunks for lanes in by_rank)
    outputs = tuple(
        (Slot(owner, lane * chunks + chunk),)
        for owner, lane in packed
        for chunk in range(chunks)
    )
    return CustomRequest(counts, (outputs,) * ranks)


def broadcast_as_custom_plan(plan: Plan) -> Plan:
    """Represent a checked fixed-root broadcast as an explicit custom layout."""
    if not isinstance(plan, Plan):
        raise TypeError("broadcast lowering requires a Plan")
    request = plan.request
    if (
        not isinstance(request, Request)
        or request.collective is not Collective.BROADCAST
    ):
        raise ValueError("broadcast lowering requires a built-in broadcast plan")
    custom = stock_request(
        StockCollective.MULTIROOT_BROADCAST,
        plan.topology.ranks,
        request.chunks,
        roots=(request.root,),
    )
    lowered = replace(plan, request=custom)
    validate(lowered)
    return lowered
