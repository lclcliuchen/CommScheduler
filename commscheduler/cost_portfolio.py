# Licensed under the MIT License.

"""Synthesize and verify minimum-cost schedules for configured message sizes."""

import json
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from hashlib import sha256

from .catalog import _scalar_width
from .exact import _exact_deadline
from .io import (
    _array,
    _read_request,
    _record,
    _request_document,
    plan_document,
    read_plan,
)
from .model import CustomRequest, Plan, Request, _integer
from .performance import (
    DEFAULT_COST_WORK_ITEMS,
    PerformanceProfile,
    _Analysis,
    _collective_key,
    _quantity,
    performance_profile_document,
    read_performance_profile,
)
from .performance_exact import CostProof, _CostSession

COST_PORTFOLIO_FORMAT = "commscheduler.cost-portfolio/v2"
MAX_PORTFOLIO_SIZES = 128
_MODEL = "synchronous-alpha-beta"
_NO_SCHEDULE = ("infeasible", "unreachable", "unaligned")
_UNPROVED = ("model-limit", "timeout", "solver-unknown", "work-limit", "cancelled")


@dataclass(frozen=True, slots=True)
class CostPortfolioPoint:
    """The independently priced witness and per-layout bounds for one size."""

    message_bytes: int
    status: str
    lower_bound_ns: int | None
    duration_ns: int | None
    plan_id: str | None
    proofs: tuple[CostProof, ...]


@dataclass(frozen=True, slots=True)
class CostPortfolio:
    """Portable proof records and witnesses for a finite set of message sizes."""

    profile: PerformanceProfile
    request: Request | CustomRequest
    element_bytes: int
    chunk_counts: tuple[int | None, ...]
    max_rounds: int
    timeout_ms: int
    max_work_items: int
    plans: tuple[tuple[str, Plan], ...]
    points: tuple[CostPortfolioPoint, ...]


@dataclass(frozen=True, slots=True)
class CostPortfolioVerification:
    """Decisive point claims re-established by a fresh bounded solve."""

    reproved_sizes: tuple[int, ...]
    unproved_sizes: tuple[int, ...]


def _scalar_extent(request, ranks):
    if isinstance(request, CustomRequest):
        return max(max(request.input_counts), max(map(len, request.output_sources)))
    return (
        max(
            request.input_count(ranks, request.root if request.root is not None else 0),
            request.output_count(ranks),
        )
        // request.chunks
    )


def _sizes(messages, element_bytes, request, ranks):
    _scalar_width(element_bytes)
    extent = _scalar_extent(request, ranks)
    sizes = {}
    custom = isinstance(request, CustomRequest)
    for offset, message in enumerate(messages):
        if offset == MAX_PORTFOLIO_SIZES:
            raise ValueError(
                f"cost portfolio supports at most {MAX_PORTFOLIO_SIZES} sizes"
            )
        _quantity(message, "message bytes", 1)
        count, remainder = divmod(message, extent * element_bytes)
        if remainder:
            raise ValueError(
                f"message size {message} is not aligned to the collective buffers"
            )
        if message in sizes:
            raise ValueError(f"cost portfolio repeats message size {message}")
        sizes[message] = {
            "count": None if custom else count,
            "elements_per_chunk": count if custom else None,
            "element_bytes": element_bytes,
        }
    if not sizes:
        raise ValueError("cost portfolio requires at least one message size")
    return dict(sorted(sizes.items()))


def _plan_id(plan):
    document = json.dumps(plan_document(plan), sort_keys=True, separators=(",", ":"))
    return sha256(document.encode()).hexdigest()


def synthesize_cost_portfolio(
    request: Request | CustomRequest,
    profile: PerformanceProfile,
    *,
    message_bytes: Iterable[int],
    element_bytes: int,
    max_rounds: int,
    timeout_ms: int,
    chunk_counts: Iterable[int] | None = None,
    max_work_items: int = DEFAULT_COST_WORK_ITEMS,
    cancel: Callable[[], bool] | None = None,
) -> CostPortfolio:
    """Prove minimum modeled time at listed sizes under a shared work budget.

    Sizes use the largest per-rank input or output buffer. A cancellation
    callback can interrupt between solver checks and leave earlier proofs intact.
    """
    solver = _CostSession(
        request, profile, max_rounds, timeout_ms, chunk_counts, max_work_items, cancel
    )
    sizes = _sizes(message_bytes, element_bytes, request, profile.topology.ranks)
    solver.analysis.budget.use(len(sizes) * len(solver.options))
    plans = {}
    points = []
    for message, size in sizes.items():
        result = solver.solve(**size, allow_unaligned=True)
        identity = duration = None
        if result.plan is not None:
            identity = _plan_id(result.plan)
            plans[identity] = result.plan
            duration = result.cost.duration_ns
        points.append(
            CostPortfolioPoint(
                message,
                result.status,
                result.lower_bound_ns,
                duration,
                identity,
                result.proofs,
            )
        )
    return CostPortfolio(
        profile,
        request,
        element_bytes,
        solver.options,
        max_rounds,
        timeout_ms,
        max_work_items,
        tuple(sorted(plans.items())),
        tuple(points),
    )


def _validate_proof(proof, aligned):
    lower, upper = proof.lower_bound_ns, proof.upper_bound_ns
    for duration in (lower, upper):
        if duration is not None:
            _integer(duration, "proof duration", 0)
    if proof.detail is not None and not isinstance(proof.detail, str):
        raise ValueError("cost proof detail must be text")
    if (proof.status != "unaligned") != aligned:
        raise ValueError("cost proof disagrees with chunk alignment")
    if proof.status in _NO_SCHEDULE:
        if lower is not None or upper is not None:
            raise ValueError("cost proof without a schedule cannot carry time bounds")
    elif proof.status == "optimal":
        if lower is None or lower != upper:
            raise ValueError("optimal cost proof requires matching time bounds")
    elif proof.status in _UNPROVED:
        if lower is None or (upper is not None and upper < lower):
            raise ValueError("unfinished cost proof has an invalid time interval")
    else:
        raise ValueError(f"unknown cost proof status {proof.status!r}")


def _validate_point(point, options, size, plans, analysis):
    if tuple(proof.chunks for proof in point.proofs) != options:
        raise ValueError("cost point proofs must match portfolio chunk counts in order")
    if point.lower_bound_ns is not None:
        _integer(point.lower_bound_ns, "point lower bound", 0)
    if point.duration_ns is not None:
        _integer(point.duration_ns, "point duration", 0)
    for proof in point.proofs:
        if proof.chunks is not None:
            _integer(proof.chunks, "proof chunk count", 1)
        _validate_proof(
            proof, proof.chunks is None or size["count"] % proof.chunks == 0
        )
    lower = min(
        (
            proof.lower_bound_ns
            for proof in point.proofs
            if proof.lower_bound_ns is not None
        ),
        default=None,
    )
    choice = min(
        (proof for proof in point.proofs if proof.upper_bound_ns is not None),
        key=lambda proof: proof.upper_bound_ns,
        default=None,
    )
    if choice is None:
        if point.plan_id is not None or point.duration_ns is not None:
            raise ValueError("cost point carries a witness without an upper bound")
        status = "incomplete" if lower is not None else "infeasible"
        if all(proof.status == "unaligned" for proof in point.proofs):
            status = "unaligned"
    else:
        if not isinstance(point.plan_id, str) or point.plan_id not in plans:
            raise ValueError("cost point references an unknown plan")
        plan = plans[point.plan_id]
        if isinstance(plan.request, Request) and plan.request.chunks != choice.chunks:
            raise ValueError("cost point does not select the lowest-cost chunk layout")
        cost = analysis.measure(plan, **size)
        if (
            cost.duration_ns != choice.upper_bound_ns
            or cost.duration_ns != point.duration_ns
        ):
            raise ValueError("cost point differs from the independently priced plan")
        status = "optimal" if cost.duration_ns == lower else "incomplete"
    if point.status != status or point.lower_bound_ns != lower:
        raise ValueError("cost point does not summarize its proof intervals")


def validate_cost_portfolio(
    portfolio: CostPortfolio, *, max_work_items: int = DEFAULT_COST_WORK_ITEMS
) -> None:
    """Validate witnesses, provenance and interval consistency without a solver."""
    analysis = _Analysis(portfolio.profile, max_work_items)
    request = portfolio.request
    request.check_ranks(portfolio.profile.topology.ranks)
    _integer(portfolio.max_rounds, "max_rounds", 0)
    _exact_deadline(portfolio.timeout_ms)
    _integer(portfolio.max_work_items, "cost work item budget", 1)
    options = portfolio.chunk_counts
    if isinstance(request, CustomRequest):
        if options != (None,):
            raise ValueError("custom cost portfolio must retain its declared layout")
    else:
        analysis.budget.use(len(options))
        for chunks in options:
            _integer(chunks, "portfolio chunk count", 1)
        if not options or tuple(sorted(set(options))) != options:
            raise ValueError("portfolio chunk counts must be increasing and distinct")
    sizes = _sizes(
        (point.message_bytes for point in portfolio.points),
        portfolio.element_bytes,
        request,
        portfolio.profile.topology.ranks,
    )
    if tuple(sizes) != tuple(point.message_bytes for point in portfolio.points):
        raise ValueError("portfolio message sizes must be increasing")
    analysis.budget.use(len(sizes) * len(options))
    plans = {}
    for identity, plan in portfolio.plans:
        if (
            _collective_key(plan.request) != _collective_key(request)
            or plan.topology != portfolio.profile.topology
            or len(plan.rounds) > portfolio.max_rounds
        ):
            raise ValueError("cost portfolio plan disagrees with the search contract")
        if (
            not isinstance(identity, str)
            or identity in plans
            or identity != _plan_id(plan)
        ):
            raise ValueError(
                "cost portfolio plan ids must be distinct and match their digests"
            )
        plans[identity] = plan
    for point in portfolio.points:
        _validate_point(point, options, sizes[point.message_bytes], plans, analysis)
    if plans.keys() != {
        point.plan_id for point in portfolio.points if point.plan_id is not None
    }:
        raise ValueError("cost portfolio contains an unused plan")


def cost_portfolio_document(portfolio: CostPortfolio) -> dict:
    """Serialize the model, reported proof bounds, and content-addressed plans."""
    return {
        "format": COST_PORTFOLIO_FORMAT,
        "model": _MODEL,
        "profile": performance_profile_document(portfolio.profile),
        "request": _request_document(portfolio.request),
        "element_bytes": portfolio.element_bytes,
        "chunk_counts": list(portfolio.chunk_counts),
        "max_rounds": portfolio.max_rounds,
        "timeout_ms": portfolio.timeout_ms,
        "max_work_items": portfolio.max_work_items,
        "plans": [
            {"id": identity, "plan": plan_document(plan)}
            for identity, plan in portfolio.plans
        ],
        "points": [
            {**asdict(point), "proofs": [asdict(proof) for proof in point.proofs]}
            for point in portfolio.points
        ],
    }


def _read_point(value):
    point = _record(
        value,
        "cost point",
        (
            "message_bytes",
            "status",
            "lower_bound_ns",
            "duration_ns",
            "plan_id",
            "proofs",
        ),
    )
    proofs = tuple(
        CostProof(
            **_record(
                item,
                "cost proof",
                ("chunks", "status", "lower_bound_ns", "upper_bound_ns", "detail"),
            )
        )
        for item in _array(point["proofs"], "cost proofs")
    )
    return CostPortfolioPoint(**{**point, "proofs": proofs})


def read_cost_portfolio(
    document, *, max_work_items: int = DEFAULT_COST_WORK_ITEMS
) -> CostPortfolio:
    """Read a portable portfolio and independently validate every saved plan."""
    fields = _record(
        document,
        "cost portfolio",
        (
            "format",
            "model",
            "profile",
            "request",
            "element_bytes",
            "chunk_counts",
            "max_rounds",
            "timeout_ms",
            "max_work_items",
            "plans",
            "points",
        ),
    )
    if fields["format"] != COST_PORTFOLIO_FORMAT or fields["model"] != _MODEL:
        raise ValueError(f"expected {COST_PORTFOLIO_FORMAT} with model {_MODEL}")
    plans = _array(fields["plans"], "portfolio plans")
    points = _array(fields["points"], "portfolio points")
    if len(plans) > len(points) or len(points) > MAX_PORTFOLIO_SIZES:
        raise ValueError("cost portfolio has too many plans or points")
    portfolio = CostPortfolio(
        read_performance_profile(fields["profile"]),
        _read_request(fields["request"]),
        fields["element_bytes"],
        tuple(_array(fields["chunk_counts"], "portfolio chunk counts")),
        fields["max_rounds"],
        fields["timeout_ms"],
        fields["max_work_items"],
        tuple(
            (plan["id"], read_plan(plan["plan"]))
            for plan in (
                _record(item, "portfolio plan", ("id", "plan")) for item in plans
            )
        ),
        tuple(map(_read_point, points)),
    )
    validate_cost_portfolio(portfolio, max_work_items=max_work_items)
    return portfolio


def verify_cost_portfolio(
    portfolio: CostPortfolio,
    *,
    timeout_ms: int,
    max_work_items: int = DEFAULT_COST_WORK_ITEMS,
    cancel: Callable[[], bool] | None = None,
) -> CostPortfolioVerification:
    """Re-establish saved optimality or infeasibility with a fresh solver budget."""
    _exact_deadline(timeout_ms)
    validate_cost_portfolio(portfolio, max_work_items=max_work_items)
    claims = tuple(
        point for point in portfolio.points if point.status in {"infeasible", "optimal"}
    )
    if not claims:
        return CostPortfolioVerification((), ())
    actual = synthesize_cost_portfolio(
        portfolio.request,
        portfolio.profile,
        message_bytes=(point.message_bytes for point in claims),
        element_bytes=portfolio.element_bytes,
        max_rounds=portfolio.max_rounds,
        timeout_ms=timeout_ms,
        max_work_items=max_work_items,
        cancel=cancel,
        chunk_counts=portfolio.chunk_counts
        if isinstance(portfolio.request, Request)
        else None,
    )
    reproved, pending = [], []
    for saved, fresh in zip(claims, actual.points, strict=True):
        message = saved.message_bytes
        for claim, checked in zip(saved.proofs, fresh.proofs, strict=True):
            if checked.status == "optimal":
                duration = checked.upper_bound_ns
                if (
                    claim.status in _NO_SCHEDULE
                    or claim.lower_bound_ns > duration
                    or (
                        claim.upper_bound_ns is not None
                        and claim.upper_bound_ns < duration
                    )
                ):
                    raise ValueError(
                        f"cost proof contradicted for {claim.chunks} chunks at {message} bytes"
                    )
            elif checked.status in _NO_SCHEDULE and claim.upper_bound_ns is not None:
                raise ValueError(
                    f"cost proof contradicted for {claim.chunks} chunks at {message} bytes"
                )
        if fresh.status == "incomplete":
            if fresh.duration_ns is not None and (
                saved.duration_ns is None or fresh.duration_ns < saved.duration_ns
            ):
                raise ValueError(
                    f"cost proof contradicted by a schedule at {message} bytes"
                )
            pending.append(message)
            continue
        if saved.status != fresh.status or saved.duration_ns != fresh.duration_ns:
            raise ValueError(
                f"cost proof contradicted by the fresh solve at {message} bytes"
            )
        reproved.append(message)
    return CostPortfolioVerification(tuple(reproved), tuple(pending))


def select_portfolio_plan(portfolio: CostPortfolio, message_bytes: int) -> Plan | None:
    """Select a proven plan for an exact configured byte size."""
    _quantity(message_bytes, "message bytes", 1)
    for point in portfolio.points:
        if point.message_bytes == message_bytes and point.status == "optimal":
            return dict(portfolio.plans)[point.plan_id]
    return None
