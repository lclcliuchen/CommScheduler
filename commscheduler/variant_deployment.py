# Licensed under the MIT License.

"""Save and resolve verified schedules for named fabric deployments."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from xml.etree import ElementTree

from .catalog import _DIGEST, CatalogQuery
from .collectives import broadcast_as_custom_plan
from .cost_portfolio import _plan_id, _scalar_extent
from .custom_launch import CustomLaunch, inspect_custom_launch
from .io import _array, _record, plan_document, read_plan
from .model import Collective, CustomRequest, Plan, _integer
from .performance import (
    DEFAULT_COST_WORK_ITEMS,
    PerformanceProfile,
    _Budget,
    _width,
    performance_profile_document,
)
from .robust import _ordered_profiles
from .robust_portfolio import (
    VariantPortfolioAssignment,
    VariantPortfolioSelection,
    _budgeted_analysis,
    _candidate_plans,
    _rebind,
    validate_variant_assignments,
)
from .runtime_protocol import RuntimeProtocol
from .runtime_reader import RuntimeProgram, read_commscheduler_xml
from .runtime_xml import export_commscheduler_xml
from .scalars import DType, _element_bytes
from .stock_launch import StockLaunch, inspect_stock_launch

VARIANT_DEPLOYMENT_FORMAT = "commscheduler.variant-deployment/v1"


@dataclass(frozen=True, slots=True)
class VariantDeploymentPlan:
    name: str
    sha256: str
    plan: Plan


@dataclass(frozen=True, slots=True)
class VariantDeploymentRoute:
    variant: str
    candidate: str
    profile_sha256: str
    duration_ns: int


@dataclass(frozen=True, slots=True)
class VariantDeployment:
    max_plans: int
    count: int | None
    elements_per_chunk: int | None
    element_bytes: int
    plans: tuple[VariantDeploymentPlan, ...]
    routes: tuple[VariantDeploymentRoute, ...]


@dataclass(frozen=True, slots=True)
class VariantNativeSchedule:
    assignment: VariantPortfolioAssignment
    query: CatalogQuery
    xml: str
    program: RuntimeProgram
    launch: CustomLaunch | StockLaunch


def _profile_id(profile):
    document = json.dumps(
        performance_profile_document(profile), sort_keys=True, separators=(",", ":")
    )
    return sha256(document.encode()).hexdigest()


def _call(deployment):
    return dict(
        count=deployment.count,
        elements_per_chunk=deployment.elements_per_chunk,
        element_bytes=deployment.element_bytes,
    )


def build_variant_deployment(
    selection: VariantPortfolioSelection,
    profiles: Mapping[str, PerformanceProfile],
    *,
    count: int | None = None,
    elements_per_chunk: int | None = None,
    element_bytes: int,
    max_work_items: int = DEFAULT_COST_WORK_ITEMS,
) -> VariantDeployment:
    """Bind verified portfolio assignments to a call and profile fingerprints."""
    profiles = dict(_ordered_profiles(profiles))
    actual = validate_variant_assignments(
        selection,
        profiles,
        count=count,
        elements_per_chunk=elements_per_chunk,
        element_bytes=element_bytes,
        max_work_items=max_work_items,
    )
    sources = {entry.name: entry.plan for entry in selection.candidates}
    return VariantDeployment(
        selection.max_plans,
        count,
        elements_per_chunk,
        element_bytes,
        tuple(
            VariantDeploymentPlan(name, _plan_id(sources[name]), sources[name])
            for name in selection.selected
        ),
        tuple(
            VariantDeploymentRoute(
                entry.variant,
                entry.candidate,
                _profile_id(profiles[entry.variant]),
                actual[entry.variant].duration_ns,
            )
            for entry in selection.assignments
        ),
    )


def variant_deployment_document(deployment: VariantDeployment) -> dict:
    """Serialize the selected schedules and the verified deployment contract."""
    return {
        "format": VARIANT_DEPLOYMENT_FORMAT,
        "max_plans": deployment.max_plans,
        "call": _call(deployment),
        "plans": [
            {"name": item.name, "sha256": item.sha256, "plan": plan_document(item.plan)}
            for item in deployment.plans
        ],
        "routes": [
            {
                "variant": route.variant,
                "candidate": route.candidate,
                "profile_sha256": route.profile_sha256,
                "duration_ns": route.duration_ns,
            }
            for route in deployment.routes
        ],
    }


def _charge_document(document, work):
    pending = [document]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            work.use(len(value))
            pending.extend(value.values())
        elif isinstance(value, list):
            work.use(len(value))
            pending.extend(value)
        elif isinstance(value, str):
            work.use(len(value))


def read_variant_deployment(
    document, *, max_work_items: int = DEFAULT_COST_WORK_ITEMS
) -> VariantDeployment:
    """Read a deployment manifest and verify its contents and plan digests."""
    work = _Budget(max_work_items)
    _charge_document(document, work)
    fields = _record(
        document,
        "variant deployment",
        ("format", "max_plans", "call", "plans", "routes"),
    )
    if fields["format"] != VARIANT_DEPLOYMENT_FORMAT:
        raise ValueError(
            f"expected variant deployment format {VARIANT_DEPLOYMENT_FORMAT}"
        )
    limit = fields["max_plans"]
    _integer(limit, "max_plans", 1)
    size = _record(
        fields["call"],
        "deployment call",
        ("count", "elements_per_chunk", "element_bytes"),
    )
    saved = _array(fields["plans"], "deployment plans")
    if not saved or len(saved) > limit:
        raise ValueError("deployment plans must respect the residency limit")
    plans = []
    names = set()
    for value in saved:
        item = _record(value, "deployment plan", ("name", "sha256", "plan"))
        name = item["name"]
        if not isinstance(name, str) or name in names:
            raise ValueError("deployment plan names must be distinct strings")
        names.add(name)
        plan_data = _record(
            item["plan"], "plan", ("format", "topology", "request", "rounds", "outputs")
        )
        topology = plan_data["topology"]
        rows = _array(plan_data["outputs"], "plan rank rows")
        if isinstance(topology, dict) and topology.get("ranks") != len(rows):
            raise ValueError(
                f"deployment plan {name!r} must declare output rows for every rank"
            )
        plan = read_plan(plan_data)
        _width(plan.request, **size)
        if item["sha256"] != _plan_id(plan):
            raise ValueError(f"deployment plan {name!r} has a different digest")
        plans.append(VariantDeploymentPlan(name, item["sha256"], plan))
    _candidate_plans(
        {item.name: item.plan for item in plans}, plans[0].plan.topology.ranks
    )

    routes = []
    variants = set()
    for value in _array(fields["routes"], "deployment routes"):
        item = _record(
            value,
            "deployment route",
            ("variant", "candidate", "profile_sha256", "duration_ns"),
        )
        name, candidate, identity = (
            item["variant"],
            item["candidate"],
            item["profile_sha256"],
        )
        if (
            not isinstance(name, str)
            or not name
            or name != name.strip()
            or name in variants
        ):
            raise ValueError(
                "deployment route variants must be distinct nonempty names"
            )
        variants.add(name)
        if not isinstance(candidate, str) or candidate not in names:
            raise ValueError(f"variant {name!r} references an unknown deployment plan")
        if not isinstance(identity, str) or _DIGEST.fullmatch(identity) is None:
            raise ValueError(f"variant {name!r} has an invalid profile digest")
        _integer(item["duration_ns"], "deployment route duration", 0)
        routes.append(VariantDeploymentRoute(**item))
    if {route.candidate for route in routes} != names:
        raise ValueError("every resident deployment plan must be assigned to a fabric")
    return VariantDeployment(
        limit,
        **size,
        plans=tuple(sorted(plans, key=lambda item: item.name)),
        routes=tuple(sorted(routes, key=lambda item: item.variant)),
    )


def resolve_variant_deployment(
    deployment: VariantDeployment,
    variant: str,
    profile: PerformanceProfile,
    *,
    count: int | None = None,
    elements_per_chunk: int | None = None,
    element_bytes: int,
    max_work_items: int = DEFAULT_COST_WORK_ITEMS,
) -> VariantPortfolioAssignment:
    """Return the verified Plan for the named active fabric and exact call."""
    if not isinstance(deployment, VariantDeployment):
        raise ValueError("provide a loaded variant deployment")
    work = _Budget(max_work_items)
    work.use(len(deployment.plans) + len(deployment.routes))
    size = dict(
        count=count, elements_per_chunk=elements_per_chunk, element_bytes=element_bytes
    )
    if size != _call(deployment):
        raise ValueError("active call differs from the deployment call")
    route = next((item for item in deployment.routes if item.variant == variant), None)
    if route is None:
        raise ValueError(f"no deployment route for active variant {variant!r}")
    source = next(
        (item for item in deployment.plans if item.name == route.candidate), None
    )
    if source is None:
        raise ValueError(f"variant {variant!r} references an unknown deployment plan")
    analysis = _budgeted_analysis(profile, work)
    if _profile_id(profile) != route.profile_sha256:
        raise ValueError(
            f"active profile for variant {variant!r} differs from its deployment digest"
        )
    plan = _rebind(source.plan, profile.topology, work)
    cost = analysis.measure(plan, **size)
    if _plan_id(source.plan) != source.sha256:
        raise ValueError(f"deployment plan {source.name!r} has a different digest")
    if cost.duration_ns != route.duration_ns:
        raise ValueError(
            f"variant {variant!r} duration differs from the current estimate"
        )
    return VariantPortfolioAssignment(variant, source.name, cost.duration_ns, plan)


def export_variant_native(
    deployment: VariantDeployment,
    variant: str,
    profile: PerformanceProfile,
    *,
    count: int | None = None,
    elements_per_chunk: int | None = None,
    dtype: DType | str,
    channels: int = 1,
    protocol: RuntimeProtocol | str = RuntimeProtocol.SIMPLE,
    compact: bool = False,
    max_work_items: int = DEFAULT_COST_WORK_ITEMS,
) -> VariantNativeSchedule:
    """Export and preflight a native XML program for one verified active call.

    The XML accepts one message size. Fixed-root Broadcast is lowered to a
    custom call with the same input and output origins. The launch report
    verifies the selected protocol, datatype, and buffer layout on the CPU.
    """
    dtype = DType(dtype)
    size = dict(
        count=count,
        elements_per_chunk=elements_per_chunk,
        element_bytes=_element_bytes(dtype, None),
    )
    assignment = resolve_variant_deployment(
        deployment, variant, profile, max_work_items=max_work_items, **size
    )
    plan = assignment.plan
    request = plan.request
    if (
        not isinstance(request, CustomRequest)
        and request.collective is Collective.BROADCAST
    ):
        plan = broadcast_as_custom_plan(plan)
    ranks = plan.topology.ranks
    custom = plan.request if isinstance(plan.request, CustomRequest) else None
    kind = (
        "custom"
        if custom is not None
        else plan.request.collective.value.replace("-", "_")
    )
    native_count = (
        count
        if custom is None
        else _scalar_extent(custom, ranks) * _width(request, **size)
    )
    query = CatalogQuery(
        kind,
        ranks,
        native_count,
        size["element_bytes"],
        request=custom,
        topology=plan.topology,
        protocol=protocol,
        dtype=dtype,
    )
    ceiling = query.message_bytes + 1
    root = ElementTree.fromstring(
        export_commscheduler_xml(
            plan,
            channels=channels,
            protocol=protocol,
            compact=compact,
            max_bytes=ceiling,
        )
    )
    if int(root.attrib["maxBytes"]) != ceiling:
        raise ValueError("exact deployment message exceeds the selected runtime window")
    root.set("minBytes", str(query.message_bytes))
    xml = ElementTree.tostring(root, encoding="unicode") + "\n"
    program = read_commscheduler_xml(xml)
    if custom is None:
        launch = inspect_stock_launch(program, query)
    else:
        launch = inspect_custom_launch(
            program, custom, count=native_count, dtype=dtype, topology=plan.topology
        )
    return VariantNativeSchedule(assignment, query, xml, program, launch)
