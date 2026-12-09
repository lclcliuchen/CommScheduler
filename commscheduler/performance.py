# Licensed under the MIT License.

"""Message-size-aware cost estimates for verified synchronous schedules."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass

from .catalog import _scalar_width
from .check import validate
from .io import _array, _record, read_topology, topology_document
from .model import Collective, CustomRequest, Plan, Topology, Transfer, _integer

PERFORMANCE_FORMAT = "commscheduler.performance-profile/v2"
DEFAULT_COST_WORK_ITEMS = 250_000
_NS_PER_SECOND = 1_000_000_000
_MAX_QUANTITY = (1 << 63) - 1


def _quantity(value, name, minimum):
    _integer(value, name, minimum)
    if value > _MAX_QUANTITY:
        raise ValueError(f"{name} exceeds the signed 64-bit range")


def _service(work, startup_ns, per_second):
    return startup_ns + (work * _NS_PER_SECOND + per_second - 1) // per_second


@dataclass(frozen=True, order=True, slots=True)
class LinkPerformance:
    source: int
    target: int
    startup_ns: int
    bytes_per_second: int

    def __post_init__(self):
        _integer(self.source, "link profile source", 0)
        _integer(self.target, "link profile target", 0)
        _quantity(self.startup_ns, "link startup_ns", 0)
        _quantity(self.bytes_per_second, "link bytes_per_second", 1)


@dataclass(frozen=True, order=True, slots=True)
class GroupPerformance:
    name: str
    startup_ns: int
    bytes_per_second: int

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("group profile requires a capacity-group name")
        _quantity(self.startup_ns, "group startup_ns", 0)
        _quantity(self.bytes_per_second, "group bytes_per_second", 1)


@dataclass(frozen=True, slots=True)
class ReductionPerformance:
    startup_ns: int
    additions_per_second: int

    def __post_init__(self):
        _quantity(self.startup_ns, "reduction startup_ns", 0)
        _quantity(self.additions_per_second, "reduction additions_per_second", 1)


@dataclass(frozen=True, slots=True)
class PerformanceProfile:
    """Explicit rates and startup times for one complete directed topology."""

    topology: Topology
    links: tuple[LinkPerformance, ...]
    groups: tuple[GroupPerformance, ...] = ()
    reduction: ReductionPerformance | None = None
    round_overhead_ns: int = 0

    def __post_init__(self):
        if not isinstance(self.topology, Topology):
            raise TypeError("performance profile requires a Topology")
        links, groups = tuple(self.links), tuple(self.groups)
        if any(not isinstance(link, LinkPerformance) for link in links) or any(
            not isinstance(group, GroupPerformance) for group in groups
        ):
            raise TypeError(
                "profile entries must be LinkPerformance and GroupPerformance records"
            )
        edges = {(link.source, link.target) for link in links}
        if len(edges) != len(links) or edges != {
            (link.source, link.target) for link in self.topology.links
        }:
            raise ValueError(
                "profile must describe each directed topology link exactly once"
            )
        names = {group.name for group in groups}
        if len(names) != len(groups) or names != {
            group.name for group in self.topology.capacity_groups
        }:
            raise ValueError(
                "profile must describe each topology capacity group exactly once"
            )
        if self.reduction is not None and not isinstance(
            self.reduction, ReductionPerformance
        ):
            raise TypeError("profile reduction must be a ReductionPerformance record")
        _quantity(self.round_overhead_ns, "round_overhead_ns", 0)
        object.__setattr__(self, "links", tuple(sorted(links)))
        object.__setattr__(self, "groups", tuple(sorted(groups)))


def read_performance_profile(document) -> PerformanceProfile:
    fields = _record(
        document,
        "performance profile",
        ("format", "topology", "links"),
        ("groups", "reduction", "round_overhead_ns"),
    )
    if fields["format"] != PERFORMANCE_FORMAT:
        raise ValueError(f"expected performance profile format {PERFORMANCE_FORMAT}")
    links = tuple(
        LinkPerformance(
            **_record(
                entry,
                "link profile",
                ("source", "target", "startup_ns", "bytes_per_second"),
            )
        )
        for entry in _array(fields["links"], "link profiles")
    )
    groups = tuple(
        GroupPerformance(
            **_record(
                entry, "group profile", ("name", "startup_ns", "bytes_per_second")
            )
        )
        for entry in _array(fields.get("groups", []), "group profiles")
    )
    reduction = None
    if "reduction" in fields:
        reduction = ReductionPerformance(
            **_record(
                fields["reduction"],
                "reduction profile",
                ("startup_ns", "additions_per_second"),
            )
        )
    return PerformanceProfile(
        read_topology(fields["topology"]),
        links,
        groups,
        reduction,
        fields.get("round_overhead_ns", 0),
    )


def performance_profile_document(profile: PerformanceProfile) -> dict:
    """Serialize all resource rates and their topology in the profile format."""
    document = {
        "format": PERFORMANCE_FORMAT,
        "topology": topology_document(profile.topology),
        "links": [asdict(link) for link in profile.links],
        "groups": [asdict(group) for group in profile.groups],
        "round_overhead_ns": profile.round_overhead_ns,
    }
    if profile.reduction is not None:
        document["reduction"] = asdict(profile.reduction)
    return document


@dataclass(frozen=True, slots=True)
class ResourceCost:
    kind: str
    resource: str
    work: int
    unit: str
    duration_ns: int


@dataclass(frozen=True, slots=True)
class RoundCost:
    round_index: int
    start_ns: int
    duration_ns: int
    resources: tuple[ResourceCost, ...]


@dataclass(frozen=True, slots=True)
class PlanCost:
    duration_ns: int
    elements_per_chunk: int
    chunk_bytes: int
    input_bytes: tuple[int, ...]
    output_bytes: tuple[int, ...]
    wire_bytes: int
    scalar_additions: int
    rounds: tuple[RoundCost, ...]


@dataclass(frozen=True, slots=True)
class CostCandidate:
    cost: PlanCost | None
    incompatible: str | None = None


@dataclass(frozen=True, slots=True)
class CostSelection:
    selected_index: int | None
    plan: Plan | None
    candidates: tuple[CostCandidate, ...]


class _CostWorkLimit(ValueError):
    pass


class _Budget:
    def __init__(self, maximum):
        _integer(maximum, "cost work item budget", 1)
        self.maximum = maximum
        self.remaining = maximum

    def use(self, count):
        self.remaining -= count
        if self.remaining < 0:
            raise _CostWorkLimit(
                f"cost analysis exceeds the budget of {self.maximum} work items"
            )


class _UnalignedCount(ValueError):
    pass


def _width(request, count, elements_per_chunk, element_bytes):
    _scalar_width(element_bytes)
    if isinstance(request, CustomRequest):
        if count is not None or elements_per_chunk is None:
            raise ValueError("custom performance analysis requires elements_per_chunk")
        _quantity(elements_per_chunk, "elements_per_chunk", 1)
        return elements_per_chunk
    if count is None or elements_per_chunk is not None:
        raise ValueError("built-in performance analysis requires a call count")
    _quantity(count, "call count", 1)
    width, remainder = divmod(count, request.chunks)
    if remainder:
        raise _UnalignedCount(
            f"call count {count} does not divide evenly into {request.chunks} chunks"
        )
    return width


def _collective_key(request):
    return (
        request
        if isinstance(request, CustomRequest)
        else (request.collective, request.root)
    )


def _layout_counts(request, ranks, budget):
    budget.use(ranks)
    inputs = tuple(request.input_count(ranks, rank) for rank in range(ranks))
    if isinstance(request, CustomRequest):
        outputs = tuple(map(len, request.output_sources))
        origins = sum(len(sources) for row in request.output_sources for sources in row)
    else:
        outputs = (request.output_count(ranks),) * ranks
        combining = request.collective in (
            Collective.ALLREDUCE,
            Collective.REDUCE_SCATTER,
        )
        origins = sum(outputs) * (ranks if combining else 1)
    budget.use(sum(inputs) + sum(outputs) + origins)
    return inputs, outputs


def _plan_counts(plan, groups_by_link, profile, budget):
    inputs, outputs = _layout_counts(plan.request, plan.topology.ranks, budget)
    budget.use(len(plan.rounds))
    work = 0
    reductions = False
    for operations in plan.rounds:
        budget.use(len(operations))
        for operation in operations:
            if isinstance(operation, Transfer):
                edge = (operation.source.rank, operation.target.rank)
                budget.use(len(groups_by_link.get(edge, ())))
                work += 1
            else:
                reductions = True
                work += len(operation.sources)
    # The independent validator propagates contributor counts, whose vectors
    # may grow on an intermediate sum even if final outputs contain fewer.
    budget.use(work * (sum(inputs) if reductions else 1))
    if reductions and profile.reduction is None:
        raise ValueError(
            "plans with reductions require a reduction performance profile"
        )
    validate(plan)
    return inputs, outputs


def _data_bytes(inputs, outputs, chunk_bytes):
    input_bytes = tuple(chunks * chunk_bytes for chunks in inputs)
    output_bytes = tuple(chunks * chunk_bytes for chunks in outputs)
    if max(max(input_bytes), max(output_bytes)) > _MAX_QUANTITY:
        raise ValueError("per-rank buffer bytes exceed the signed 64-bit range")
    return input_bytes, output_bytes


def _round_loads(operations, groups_by_link, width, chunk_bytes):
    links, groups, additions = Counter(), Counter(), Counter()
    for operation in operations:
        if isinstance(operation, Transfer):
            edge = (operation.source.rank, operation.target.rank)
            links[edge] += chunk_bytes
            for group in groups_by_link[edge]:
                groups[group.name] += chunk_bytes
        else:
            additions[operation.target.rank] += (len(operation.sources) - 1) * width
    return links, groups, additions


class _Analysis:
    def __init__(self, profile, max_work_items):
        if not isinstance(profile, PerformanceProfile):
            raise TypeError("performance analysis requires a PerformanceProfile")
        self.profile = profile
        self.budget = _Budget(max_work_items)
        topology = profile.topology
        self.topology_work = (
            topology.ranks
            + len(topology.links)
            + sum(len(group.links) for group in topology.capacity_groups)
        )
        self.budget.use(self.topology_work)
        self.groups_by_link = topology.groups_by_link()
        self.links = {(link.source, link.target): link for link in profile.links}
        self.groups = {group.name: group for group in profile.groups}

    def measure(self, plan, *, count, elements_per_chunk, element_bytes):
        if not isinstance(plan, Plan):
            raise TypeError("performance analysis requires Plan records")
        if plan.topology != self.profile.topology:
            raise ValueError("schedule topology does not match the performance profile")
        self.budget.use(self.topology_work)
        inputs, outputs = _plan_counts(
            plan, self.groups_by_link, self.profile, self.budget
        )
        width = _width(plan.request, count, elements_per_chunk, element_bytes)
        chunk_bytes = width * element_bytes
        input_bytes, output_bytes = _data_bytes(inputs, outputs, chunk_bytes)
        elapsed = wire_bytes = additions_total = 0
        rounds = []
        for step, operations in enumerate(plan.rounds):
            links, groups, additions = _round_loads(
                operations, self.groups_by_link, width, chunk_bytes
            )
            work = tuple(self._round_resources(links, groups, additions))
            duration = self.profile.round_overhead_ns + max(
                (resource.duration_ns for resource in work), default=0
            )
            rounds.append(RoundCost(step, elapsed, duration, work))
            elapsed += duration
            wire_bytes += sum(links.values())
            additions_total += sum(additions.values())
        return PlanCost(
            elapsed,
            width,
            chunk_bytes,
            input_bytes,
            output_bytes,
            wire_bytes,
            additions_total,
            tuple(rounds),
        )

    @staticmethod
    def _bandwidth(kind, name, load, profile):
        return ResourceCost(
            kind,
            name,
            load,
            "bytes",
            _service(load, profile.startup_ns, profile.bytes_per_second),
        )

    def _round_resources(self, links, groups, additions):
        for edge, load in sorted(links.items()):
            yield self._bandwidth(
                "link", f"{edge[0]}->{edge[1]}", load, self.links[edge]
            )
        for name, load in sorted(groups.items()):
            yield self._bandwidth("group", name, load, self.groups[name])
        for rank, load in sorted(additions.items()):
            profile = self.profile.reduction
            duration = _service(load, profile.startup_ns, profile.additions_per_second)
            yield ResourceCost("reduction", str(rank), load, "additions", duration)


def estimate_plan_cost(
    plan: Plan,
    profile: PerformanceProfile,
    *,
    count: int | None = None,
    elements_per_chunk: int | None = None,
    element_bytes: int,
    max_work_items: int = DEFAULT_COST_WORK_ITEMS,
) -> PlanCost:
    """Price the verified barriers and resource loads of one schedule."""
    return _Analysis(profile, max_work_items).measure(
        plan,
        count=count,
        elements_per_chunk=elements_per_chunk,
        element_bytes=element_bytes,
    )


def select_plan_by_cost(
    plans: Iterable[Plan],
    profile: PerformanceProfile,
    *,
    count: int | None = None,
    elements_per_chunk: int | None = None,
    element_bytes: int,
    max_work_items: int = DEFAULT_COST_WORK_ITEMS,
) -> CostSelection:
    """Select the lowest estimate for one collective call, with stable ties."""
    analysis = _Analysis(profile, max_work_items)
    key = None
    index = selected = best = None
    candidates = []
    for offset, plan in enumerate(plans):
        analysis.budget.use(1)
        if not isinstance(plan, Plan):
            raise TypeError("performance selection requires Plan records")
        actual = _collective_key(plan.request)
        if key is None:
            key = actual
        elif actual != key:
            raise ValueError(
                "performance candidates must implement the same collective contract"
            )
        try:
            cost = analysis.measure(
                plan,
                count=count,
                elements_per_chunk=elements_per_chunk,
                element_bytes=element_bytes,
            )
        except _UnalignedCount as error:
            candidates.append(CostCandidate(None, str(error)))
        else:
            candidates.append(CostCandidate(cost))
            if best is None or cost.duration_ns < best:
                index, selected, best = offset, plan, cost.duration_ns
    if not candidates:
        raise ValueError("performance selection needs at least one candidate plan")
    return CostSelection(index, selected, tuple(candidates))
