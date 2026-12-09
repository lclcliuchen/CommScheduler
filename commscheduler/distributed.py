# Licensed under the MIT License.

"""Stitch local AllToAll schedules across directed host fabrics."""

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from itertools import islice, pairwise

from .check import validate
from .distributed_exact import _solve_routes
from .exact import DEFAULT_EXACT_TIMEOUT_MS, _budget_ms, _exact_deadline, _ExactUnproved
from .hierarchy import HIERARCHY_FORMAT, RankGroup, _partition, _path, read_hierarchy
from .io import _array, _record, plan_document, read_plan
from .model import (
    CapacityGroup,
    Collective,
    Link,
    Plan,
    Request,
    Slot,
    Topology,
    Transfer,
    _integer,
)
from .planner import _Builder, _Routes, _Value, compile_plan

DEFAULT_DISTRIBUTED_WORK_ITEMS = 250_000
DISTRIBUTED_FORMAT = "commscheduler.distributed-alltoall/v2"


@dataclass(frozen=True, slots=True)
class DistributedRoute:
    """One AllToAll lane's rank path and actual abstract transmission rounds."""

    source: int
    target: int
    lane: int
    path: tuple[int, ...]
    rounds: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class DistributedAlltoall:
    """A normal Plan and its host decomposition witness."""

    plan: Plan
    hosts: tuple[RankGroup, ...]
    mode: str
    allow_relay: bool
    routes: tuple[DistributedRoute, ...]


class _Work:
    def __init__(self, maximum, *, deadline=None):
        _integer(maximum, "distributed work item budget", 1)
        self.maximum = maximum
        self.remaining = maximum
        self.deadline = deadline

    def use(self, count):
        self.remaining -= count
        if self.remaining < 0:
            message = (
                f"distributed synthesis exceeds its {self.maximum} work item budget"
            )
            if self.deadline is not None:
                raise _ExactUnproved(
                    "work-limit", f"{message}; minimum remains unproved"
                )
            raise ValueError(message)
        if self.deadline is not None:
            _budget_ms(self.deadline)


@dataclass(frozen=True, slots=True)
class _Path:
    peers: tuple[int, ...]
    fabric: tuple[int, int] | None = None
    floors: tuple[int, ...] = ()


@dataclass(slots=True)
class _Delivery:
    source: int
    target: int
    lane: int
    route: _Path
    value: _Value | None = None
    rounds: list[int] = field(default_factory=list)

    def witness(self):
        return DistributedRoute(
            self.source, self.target, self.lane, self.route.peers, tuple(self.rounds)
        )


def _options(mode, allow_relay):
    if mode not in ("pipelined", "staged", "exact"):
        raise ValueError("distributed mode must be 'pipelined', 'staged', or 'exact'")
    if type(allow_relay) is not bool:
        raise ValueError("allow_relay must be a boolean")


def _shape_limit(topology, request, work):
    work.use(
        topology.ranks
        + len(topology.links)
        + sum(len(group.links) for group in topology.capacity_groups)
    )
    work.use(topology.ranks * topology.ranks * request.chunks)


def _alltoall(plan):
    return (
        isinstance(plan.request, Request)
        and plan.request.collective is Collective.ALLTOALL
    )


def _producers(plan, work):
    producers = {}
    work.use(len(plan.rounds))
    for step, operations in enumerate(plan.rounds):
        work.use(len(operations))
        if any(not isinstance(op, Transfer) for op in operations):
            raise ValueError(
                "distributed AllToAll schedules can only contain transfers"
            )
        for op in operations:
            producers[op.target] = (op.source, step)
    return producers


def _trace(plan, producers, source, target, lane, work):
    chunks = plan.request.chunks
    origin = Slot(source, target * chunks + lane)
    value = Slot(target, plan.outputs[target][source * chunks + lane])
    peers, rounds, reached = [target], [], []
    while value != origin:
        work.use(1)
        reached.append(value)
        value, step = producers[value]
        peers.append(value.rank)
        rounds.append(step)
    return tuple(reversed(peers)), tuple(reversed(rounds)), reached


def _local_topology(topology, members, links):
    identifiers = {rank: index for index, rank in enumerate(members)}
    local_edges = {(link.source, link.target) for link in links}
    local_groups = []
    for group in topology.capacity_groups:
        edges = local_edges.intersection(group.links)
        if edges:
            local_groups.append(
                CapacityGroup(
                    group.name,
                    group.capacity,
                    tuple(
                        (identifiers[source], identifiers[target])
                        for source, target in edges
                    ),
                )
            )
    return Topology(
        len(members),
        tuple(
            Link(
                identifiers[link.source],
                identifiers[link.target],
                link.capacity,
                link.cost,
            )
            for link in links
        ),
        tuple(local_groups),
    )


def _local_deliveries(topology, hosts, local_links, request, template, work):
    if template is not None:
        if (
            not isinstance(template, Plan)
            or not _alltoall(template)
            or template.request != request
        ):
            raise ValueError(
                "local template must be an AllToAll Plan with the requested chunk count"
            )
        _shape_limit(template.topology, request, work)
        template_producers = _producers(template, work)
        validate(template)
    for host in hosts:
        members = host.members
        host_links = local_links[host.leader]
        work.use(len(members) * (len(members) + len(host_links)))
        work.use(sum(len(group.links) for group in topology.capacity_groups))
        if template is None:
            work.use(len(members) ** 3 * request.chunks)
            local = _local_topology(topology, members, host_links)
            try:
                plan = compile_plan(local, request)
            except ValueError as error:
                raise ValueError(
                    f"host {host.leader} cannot synthesize local AllToAll: {error}"
                ) from error
            producers = _producers(plan, work)
            validate(plan)
        else:
            if template.topology.ranks != len(members):
                raise ValueError(
                    f"local template rank count does not match host {host.leader}"
                )
            plan, producers = template, template_producers
        available = {(link.source, link.target) for link in host_links}
        for src, source in enumerate(members):
            for dst, target in enumerate(members):
                if source != target:
                    for lane in range(request.chunks):
                        path, floors, _ = _trace(plan, producers, src, dst, lane, work)
                        peers = tuple(members[rank] for rank in path)
                        if any(edge not in available for edge in pairwise(peers)):
                            raise ValueError(
                                f"local template for host {host.leader} uses an unavailable directed link"
                            )
                        yield _Delivery(
                            source, target, lane, _Path(peers, floors=floors)
                        )


def _fabric_window(peers, owners):
    crossing = [
        hop
        for hop, (source, target) in enumerate(pairwise(peers))
        if owners[source] != owners[target]
    ]
    return (crossing[0], crossing[-1] + 1) if crossing else None


def _route_choices(topology, owners, cross_links, local_links, allow_relay, work):
    local = _Routes(
        Topology(
            topology.ranks,
            tuple(link for links in local_links.values() for link in links),
        )
    )
    network = _Routes(topology) if allow_relay else None
    ranks = range(topology.ranks)
    for source in ranks:
        for target in ranks:
            src_host, dst_host = owners[source], owners[target]
            if src_host == dst_host:
                continue
            candidates = []
            for link in cross_links.get((src_host, dst_host), ()):
                work.use(1)
                collect = _path(local, source, link.source)
                deliver = _path(local, link.target, target)
                if collect is not None and deliver is not None:
                    work.use(len(collect) + 1 + len(deliver))
                    candidates.append(
                        _Path(
                            (source, *collect, link.target, *deliver),
                            (len(collect), len(collect) + 1),
                        )
                    )
            if not candidates:
                peers = _path(network, source, target) if network else None
                if peers is None:
                    raise ValueError(
                        f"no {'fabric' if allow_relay else 'direct host'} route for ranks {source}->{target}"
                    )
                work.use(len(peers))
                path = (source, *peers)
                candidates.append(_Path(path, _fabric_window(path, owners)))
            yield source, target, tuple(candidates)


def _start(builder, delivery, chunks):
    delivery.value = builder.input(
        delivery.source, delivery.target * chunks + delivery.lane
    )
    delivery.rounds.clear()


def _place(builder, delivery, start, end, earliest, work):
    route = delivery.route
    for hop in range(start, end):
        floor = route.floors[hop] if route.floors else 0
        peer = route.peers[hop + 1]
        available = max(delivery.value.ready, earliest, floor)
        step = _available_round(
            builder, (delivery.value.slot.rank, peer), available, work
        )
        delivery.value = builder.transfer(replace(delivery.value, ready=step), peer)
        delivery.rounds.append(step)


def _available_round(builder, edge, earliest, work):
    budgets = builder.budgets[edge]
    work.use(len(budgets))
    step = max(earliest, *(budget.first_free for budget in budgets))
    while any(budget.full(step) for budget in budgets):
        work.use(len(budgets))
        step += 1
    return step


def _finish(builder, route, work):
    step = 0
    for edge in pairwise(route.peers):
        step = _available_round(builder, edge, step, work) + 1
    return step


def _staged(topology, request, local, remote, work):
    builder = _Builder(topology, request)
    for job in (*local, *remote):
        _start(builder, job, request.chunks)
    for job in local:
        _place(builder, job, 0, len(job.route.peers) - 1, 0, work)
    for job in remote:
        _place(builder, job, 0, job.route.fabric[0], 0, work)
    fabric_start = len(builder.rounds)
    for job in remote:
        _place(builder, job, *job.route.fabric, fabric_start, work)
    ingress_start = len(builder.rounds)
    for job in remote:
        _place(
            builder,
            job,
            job.route.fabric[1],
            len(job.route.peers) - 1,
            ingress_start,
            work,
        )
    return builder


def _pipelined(topology, request, local, pairs, work):
    builder = _Builder(topology, request)
    for job in local:
        _start(builder, job, request.chunks)
        _place(builder, job, 0, len(job.route.peers) - 1, 0, work)
    ordered = sorted(
        pairs, key=lambda item: (-min(len(path.peers) for path in item[2]), item[:2])
    )
    costs = {(link.source, link.target): link.cost for link in topology.links}
    remote = []
    for source, target, choices in ordered:
        priorities = tuple(
            (
                len(path.peers),
                sum(costs[edge] for edge in pairwise(path.peers)),
                path.peers,
            )
            for path in choices
        )
        for lane in range(request.chunks):
            _, route = min(
                zip(priorities, choices, strict=True),
                key=lambda entry: (_finish(builder, entry[1], work), entry[0]),
            )
            job = _Delivery(source, target, lane, route)
            _start(builder, job, request.chunks)
            _place(builder, job, 0, len(route.peers) - 1, 0, work)
            remote.append(job)
    return builder, remote


def _place_exact(topology, request, local, pairs, maximum, deadline, work):
    layouts = [(job.source, job.target, job.lane, (job.route,)) for job in local]
    for source, target, choices in pairs:
        work.use(request.chunks)
        layouts.extend(
            (source, target, lane, choices) for lane in range(request.chunks)
        )
    rounds, selected = _solve_routes(
        topology, tuple(row[3] for row in layouts), maximum, deadline, work
    )
    builder = _Builder(topology, request)
    deliveries = []
    for (source, target, lane, choices), (index, placements) in zip(
        layouts, selected, strict=True
    ):
        job = _Delivery(source, target, lane, choices[index])
        _start(builder, job, request.chunks)
        for peer, step in zip(job.route.peers[1:], placements, strict=True):
            work.use(1)
            job.value = builder.transfer(
                replace(job.value, ready=max(job.value.ready, step)), peer
            )
            if job.value.ready != step + 1:
                raise RuntimeError(
                    "exact distributed placement exceeded a capacity constraint"
                )
            job.rounds.append(step)
        deliveries.append(job)
    if len(builder.rounds) != rounds:
        raise RuntimeError("exact distributed schedule contradicted the proven horizon")
    return builder, tuple(deliveries)


def compile_distributed_alltoall(
    topology: Topology,
    groups: Iterable[RankGroup],
    *,
    chunks: int = 1,
    local_template: Plan | None = None,
    mode: str = "pipelined",
    allow_relay: bool = False,
    max_work_items: int = DEFAULT_DISTRIBUTED_WORK_ITEMS,
    max_rounds: int | None = None,
    timeout_ms: int | None = None,
) -> DistributedAlltoall:
    """Compose and validate gateway paths with optional exact round placement."""
    _options(mode, allow_relay)
    if not isinstance(topology, Topology):
        raise TypeError("distributed AllToAll requires a Topology")
    deadline = None
    if mode == "exact":
        if max_rounds is None:
            raise ValueError("exact distributed planning requires max_rounds")
        _integer(max_rounds, "max_rounds", 0)
        deadline = _exact_deadline(
            DEFAULT_EXACT_TIMEOUT_MS if timeout_ms is None else timeout_ms
        )
    elif max_rounds is not None or timeout_ms is not None:
        raise ValueError("max_rounds and timeout_ms require exact distributed planning")
    request = Request(Collective.ALLTOALL, chunks)
    work = _Work(max_work_items, deadline=deadline)
    _shape_limit(topology, request, work)
    hosts = tuple(islice(groups, topology.ranks + 1))
    if len(hosts) > topology.ranks:
        raise ValueError("distributed AllToAll has more hosts than ranks")
    owners = _partition(topology, hosts)
    hosts = tuple(sorted(hosts, key=lambda host: host.leader))
    local_links = {host.leader: [] for host in hosts}
    cross_links = {}
    for link in topology.links:
        pair = (owners[link.source], owners[link.target])
        if pair[0] == pair[1]:
            local_links[pair[0]].append(link)
        else:
            cross_links.setdefault(pair, []).append(link)
    work.use(topology.ranks * len(topology.links))
    local = tuple(
        _local_deliveries(topology, hosts, local_links, request, local_template, work)
    )
    pairs = _route_choices(
        topology, owners, cross_links, local_links, allow_relay, work
    )
    if mode == "exact":
        builder, jobs = _place_exact(
            topology, request, local, pairs, max_rounds, deadline, work
        )
    else:
        builder, remote = _pipelined(topology, request, local, pairs, work)
        if mode == "staged":
            builder = _staged(topology, request, local, remote, work)
        jobs = (*local, *remote)

    outputs = [list(range(topology.ranks * chunks)) for _ in range(topology.ranks)]
    deliveries = sorted(jobs, key=lambda job: (job.source, job.target, job.lane))
    for job in deliveries:
        outputs[job.target][job.source * chunks + job.lane] = job.value.slot.index
    plan = Plan(topology, request, builder.rounds, outputs)
    result = DistributedAlltoall(
        plan, hosts, mode, allow_relay, tuple(job.witness() for job in deliveries)
    )
    validate_distributed_alltoall(result, max_work_items=max_work_items)
    return result


def _check_delivery(route, source, target, lane, plan, producers, work):
    if not isinstance(route, DistributedRoute):
        raise TypeError("expected a DistributedRoute witness")
    if (route.source, route.target, route.lane) != (source, target, lane):
        raise ValueError("distributed witnesses do not match AllToAll source order")
    path, rounds, slots = _trace(plan, producers, source, target, lane, work)
    if route.path != path or route.rounds != rounds:
        raise ValueError(
            f"distributed witness for {source}->{target} lane {lane} does not match the schedule"
        )
    return slots


def validate_distributed_alltoall(
    result: DistributedAlltoall,
    *,
    max_work_items: int = DEFAULT_DISTRIBUTED_WORK_ITEMS,
) -> None:
    """Check capacity and provenance, then reconstruct the actual host handoffs."""
    if not isinstance(result, DistributedAlltoall):
        raise TypeError("expected a DistributedAlltoall result")
    plan = result.plan
    if not isinstance(plan, Plan) or not _alltoall(plan):
        raise ValueError("a distributed witness requires an AllToAll Plan")
    _options(result.mode, result.allow_relay)
    work = _Work(max_work_items)
    topology, request = plan.topology, plan.request
    _shape_limit(topology, request, work)
    owners = _partition(topology, result.hosts)
    ranks, chunks = topology.ranks, request.chunks
    if len(result.routes) != ranks * (ranks - 1) * chunks:
        raise ValueError(
            "distributed witnesses must account for every off-diagonal lane"
        )
    producers = _producers(plan, work)
    validate(plan)
    witnessed = set()
    stages = ([], [], [])
    routes = iter(result.routes)
    for source in range(ranks):
        for target in range(ranks):
            if source == target:
                if any(
                    plan.outputs[target][source * chunks + lane]
                    != target * chunks + lane
                    for lane in range(chunks)
                ):
                    raise ValueError(
                        "a diagonal AllToAll lane must remain in its input slot"
                    )
                continue
            for lane in range(chunks):
                route = next(routes)
                witnessed.update(
                    _check_delivery(route, source, target, lane, plan, producers, work)
                )
                fabric = _fabric_window(route.path, owners)
                if owners[source] == owners[target]:
                    if fabric is not None:
                        raise ValueError("a local AllToAll lane leaves its host")
                    stages[0].extend(route.rounds)
                else:
                    start, end = fabric
                    if not result.allow_relay and end - start != 1:
                        raise ValueError(
                            "a direct AllToAll lane crosses more than one fabric link"
                        )
                    stages[0].extend(route.rounds[:start])
                    stages[1].extend(route.rounds[start:end])
                    stages[2].extend(route.rounds[end:])
    if len(witnessed) != len(producers):
        raise ValueError("distributed schedule contains transfers without witnesses")
    if result.mode == "staged" and any(
        max(earlier, default=-1) >= min(later)
        for earlier, later in pairwise(stages)
        if later
    ):
        raise ValueError("staged AllToAll violates a phase boundary")


def distributed_alltoall_document(result: DistributedAlltoall) -> dict:
    """Serialize a normal schedule together with its host and route witness."""
    return {
        "format": DISTRIBUTED_FORMAT,
        "hierarchy": {
            "format": HIERARCHY_FORMAT,
            "groups": [
                {"leader": host.leader, "members": list(host.members)}
                for host in result.hosts
            ],
        },
        "mode": result.mode,
        "allow_relay": result.allow_relay,
        "plan": plan_document(result.plan),
        "routes": [
            {
                "source": route.source,
                "target": route.target,
                "lane": route.lane,
                "path": list(route.path),
                "rounds": list(route.rounds),
            }
            for route in result.routes
        ],
    }


def read_distributed_alltoall(
    document, *, max_work_items: int = DEFAULT_DISTRIBUTED_WORK_ITEMS
) -> DistributedAlltoall:
    """Read and independently verify a persisted distributed AllToAll witness."""
    document = _record(
        document,
        "distributed AllToAll witness",
        ("format", "hierarchy", "mode", "allow_relay", "plan", "routes"),
    )
    if document["format"] != DISTRIBUTED_FORMAT:
        raise ValueError(f"expected witness format {DISTRIBUTED_FORMAT}")
    plan = read_plan(document["plan"])
    hosts = read_hierarchy(document["hierarchy"])
    entries = _array(document["routes"], "distributed route witnesses")
    work = _Work(max_work_items)
    work.use(len(entries))
    routes = []
    for entry in entries:
        fields = _record(
            entry, "distributed route", ("source", "target", "lane", "path", "rounds")
        )
        path, rounds = (
            _array(fields[name], f"route {name}") for name in ("path", "rounds")
        )
        work.use(len(path) + len(rounds))
        for value in (
            *path,
            *rounds,
            fields["source"],
            fields["target"],
            fields["lane"],
        ):
            _integer(value, "route coordinate", 0)
        routes.append(
            DistributedRoute(
                fields["source"],
                fields["target"],
                fields["lane"],
                tuple(path),
                tuple(rounds),
            )
        )
    result = DistributedAlltoall(
        plan, hosts, document["mode"], document["allow_relay"], tuple(routes)
    )
    validate_distributed_alltoall(result, max_work_items=max_work_items)
    return result
