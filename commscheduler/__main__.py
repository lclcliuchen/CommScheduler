# Licensed under the MIT License.

"""Command-line interface for topology, validation, CPU replay, and export."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import (
    __version__,
    CatalogQuery,
    Collective,
    CostProof,
    CustomRequest,
    DType,
    RankBuffers,
    RankLocation,
    Request,
    RuntimeProtocol,
    StockCollective,
    Topology,
    WorkloadRequest,
    WorkloadReservation,
    bind_nvidia_gpu_inventory,
    broadcast_as_custom_plan,
    build_variant_deployment,
    certify_bounds,
    certify_variant_bounds,
    compile_distributed_alltoall,
    compile_exact_hierarchical_reduction,
    compile_fused_reduction,
    compile_hierarchical_plan,
    compile_joint_workload,
    compile_pareto_frontier,
    compile_pipeline,
    compile_plan,
    compile_program,
    compile_workload,
    compose_plans,
    cost_portfolio_document,
    distributed_alltoall_document,
    estimate_plan_cost,
    estimate_variant_costs,
    expand_fused_reduction,
    expand_plan_instances,
    export_cost_portfolio_catalog,
    export_fused_reduction_xml,
    export_commscheduler_xml,
    find_topology_isomorphism,
    fused_reduction_document,
    hierarchy_document,
    inspect_custom_launch,
    inspect_runtime_traffic,
    inspect_stock_launch,
    inspect_variant_topologies,
    intersect_topologies,
    load_rank_buffers,
    load_runtime_catalog,
    materialize_pipeline,
    migrate_fabric_catalog,
    migrate_fabric_xml,
    numa_rank_groups,
    pad_custom_plan,
    padded_layout_document,
    parse_nvidia_gpu_inventory,
    parse_nvidia_peer_access,
    parse_nvidia_smi_topology,
    pipeline_document,
    plan_for_variants,
    propose_variant_plans,
    read_cost_portfolio,
    read_distributed_alltoall,
    read_fused_reduction,
    read_hierarchy,
    read_joint_workload,
    read_commscheduler_xml,
    read_padded_layout,
    read_performance_profile,
    read_pipeline,
    read_program,
    read_workload_jobs,
    read_workload_schedule,
    relabel_commscheduler_xml,
    replay_padded_message,
    replay_plan,
    replay_runtime_message,
    replay_runtime_program,
    restrict_nvidia_peer_access,
    select_fabric_devices,
    select_plan_by_cost,
    select_portfolio_plan,
    select_variant_plan,
    select_variant_portfolio,
    stock_request,
    summarize_topology,
    synthesize_cost_portfolio,
    synthesize_pipeline,
    synthesize_plan_by_cost,
    synthesize_variant_layouts_by_cost,
    synthesize_variant_plan_by_cost,
    transplant_plan,
    validate,
    validate_across_variants,
    validate_fused_reduction,
    validate_hierarchical_reduction,
    validate_pipeline,
    validate_runtime_program,
    validate_with_capacity,
    validate_workload,
    variant_deployment_document,
    verify_cost_portfolio,
    verify_native_config,
    verify_runtime_replay,
    workload_schedule_document,
    write_native_config,
    write_rank_buffers,
)
from .bounds import DEFAULT_BOUND_WORK_ITEMS
from .catalog_capacity import capacity_document
from .catalog_compaction import write_compact_catalog
from .catalog_memory import catalog_scratch, scratch_document
from .composition import DEFAULT_COMPOSITION_WORK_ITEMS
from .distributed import DEFAULT_DISTRIBUTED_WORK_ITEMS
from .exact import DEFAULT_EXACT_TIMEOUT_MS
from .fabric_io import (
    composed_fabric_document,
    load_fabric_layout,
    read_composed_fabric,
    read_fabric_layout,
)
from .fabric_migration import (
    FabricPlanMigration,
    migrate_fabric_plan,
    repair_fabric_plan,
)
from .fabric_performance import (
    project_fabric_performance_profile,
    read_fabric_performance_profile,
)
from .fabric_topology import DEFAULT_FABRIC_REPLICATION_WORK_ITEMS, replicate_fabric
from .fused_reduction import DEFAULT_FUSED_WORK_ITEMS
from .hierarchical_exact import DEFAULT_HIERARCHICAL_WORK_ITEMS
from .hierarchy import HIERARCHY_FORMAT
from .io import (
    custom_collective_document,
    export_csv,
    export_dot,
    plan_document,
    read_custom_collective,
    read_plan,
    read_topology,
    topology_document,
)
from .isomorphism import DEFAULT_ISOMORPHISM_STATES
from .message import DEFAULT_MESSAGE_WORK_ITEMS
from .plan_comparison import compare_plans
from .performance import DEFAULT_COST_WORK_ITEMS, performance_profile_document
from .replan import DEFAULT_MAX_EXTRA_TRANSFERS, replan_collective
from .replication import DEFAULT_MAX_WORK_ITEMS
from .runtime_reader import MAX_XML_BYTES
from .scalars import _element_bytes
from .workload import DEFAULT_WORKLOAD_WORK_ITEMS

_STOCK_NAMES = tuple(kind.value for kind in StockCollective)
_PLAN_NAMES = tuple(kind.value for kind in Collective) + _STOCK_NAMES


def _read(filename):
    if filename == "-":
        return json.load(sys.stdin)
    with Path(filename).open(encoding="utf-8") as stream:
        return json.load(stream)


def _write(filename, content):
    if filename == "-":
        sys.stdout.write(content)
        return
    output = Path(filename)
    staged = None
    try:
        with NamedTemporaryFile(
            "w", dir=output.parent, encoding="utf-8", newline="", delete=False
        ) as stream:
            staged = Path(stream.name)
            stream.write(content)
        staged.replace(output)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def _write_json(filename, data):
    _write(filename, json.dumps(data, indent=2, allow_nan=False) + "\n")


def _topology(args):
    topology = Topology.preset(args.shape, args.ranks, args.capacity)
    _write_json(args.output, topology_document(topology))


def _inspect_topology(args):
    topology = read_topology(_read(args.topology))
    _write_json(args.output, summarize_topology(topology))


def _capture_text(source):
    return (
        sys.stdin.read() if source == "-" else Path(source).read_text(encoding="utf-8")
    )


def _import_topology(args):
    if args.leader and args.format != "hierarchy":
        raise ValueError("--leader requires --format hierarchy")
    if [args.capture, args.gpu_inventory, *args.peer_access].count("-") > 1:
        raise ValueError("only one input document can come from standard input")
    imported = parse_nvidia_smi_topology(_capture_text(args.capture))
    if args.devices is not None:
        imported = imported.select_devices(args.devices)
    if args.peer_access:
        imported = restrict_nvidia_peer_access(
            imported,
            (
                parse_nvidia_peer_access(_capture_text(path))
                for path in args.peer_access
            ),
        )
    identities = (
        bind_nvidia_gpu_inventory(
            imported, parse_nvidia_gpu_inventory(_capture_text(args.gpu_inventory))
        )
        if args.gpu_inventory is not None
        else ()
    )
    if args.format == "hierarchy":
        document = hierarchy_document(numa_rank_groups(imported, leaders=args.leader))
    elif args.format == "ranks":
        document = [
            {"rank": rank, "device": device, **asdict(affinity)}
            for rank, (device, affinity) in enumerate(
                zip(imported.gpu_labels, imported.affinities, strict=True)
            )
        ]
        if identities:
            for row, identity in zip(document, identities, strict=True):
                row.update(uuid=identity.uuid, pci_bus_id=identity.pci_bus_id)
    else:
        document = topology_document(imported.topology)
    _write_json(args.output, document)


def _write_fabric(args, fabric):
    document = composed_fabric_document(fabric)
    _write_json(
        args.output, document if args.format == "bundle" else document[args.format]
    )


def _compose_fabric(args):
    fabric = (
        read_fabric_layout(_read(args.layout), capture_directory=Path.cwd())
        if args.layout == "-"
        else load_fabric_layout(args.layout)
    )
    _write_fabric(args, fabric)


def _replicate_fabric(args):
    fabric = replicate_fabric(
        read_topology(_read(args.topology)),
        args.hosts,
        remote_capacity=args.remote_capacity,
        remote_cost=args.remote_cost,
        ingress_capacity=args.ingress_capacity,
        egress_capacity=args.egress_capacity,
        leader=args.leader,
        devices=args.devices,
        max_work_items=args.max_work_items,
    )
    _write_fabric(args, fabric)


def _select_fabric(args):
    source = read_composed_fabric(_read(args.fabric))
    selected = select_fabric_devices(
        source,
        (RankLocation(*device) for device in args.device),
        leaders=(RankLocation(*device) for device in args.leader),
    )
    _write_fabric(args, selected)


def _bind_fabric_profile(args):
    if (args.fabric, args.from_fabric, args.profile).count("-") > 1:
        raise ValueError("only one input document can come from standard input")
    if args.allow_removed_links and args.from_fabric is None:
        raise ValueError("--allow-removed-links requires --from-fabric")
    fabric = read_composed_fabric(_read(args.fabric))
    source = (
        fabric
        if args.from_fabric is None
        else read_composed_fabric(_read(args.from_fabric))
    )
    profile = read_fabric_performance_profile(source, _read(args.profile))
    if args.from_fabric is not None:
        profile = project_fabric_performance_profile(
            source, fabric, profile, allow_removed_links=args.allow_removed_links
        )
    _write_json(args.output, performance_profile_document(profile))


def _fabric_replacements(args):
    return (
        (RankLocation(old_host, old_device), RankLocation(new_host, new_device))
        for old_host, old_device, new_host, new_device in args.replace_device
    )


def _migrate_fabric_plan(args):
    if (args.schedule, args.source, args.target, args.inputs).count("-") > 1:
        raise ValueError("only one input document can come from standard input")
    if args.format == "inputs" and args.inputs is None:
        raise ValueError("--format inputs requires --inputs")
    if args.format != "inputs" and (
        args.inputs is not None or args.elements_per_chunk is not None
    ):
        raise ValueError("--inputs and --elements-per-chunk require --format inputs")
    migration = migrate_fabric_plan(
        read_plan(_read(args.schedule)),
        read_composed_fabric(_read(args.source)),
        read_composed_fabric(_read(args.target)),
        replacements=_fabric_replacements(args),
    )
    if args.format == "mapping":
        document = {
            "source_to_target": migration.source_to_target,
            "target_to_source": migration.target_to_source,
        }
    elif args.format == "inputs":
        width = 1 if args.elements_per_chunk is None else args.elements_per_chunk
        document = migration.pack_inputs(_read(args.inputs), elements_per_chunk=width)
    else:
        document = plan_document(migration.plan)
    _write_json(args.output, document)


def _repair_fabric_plan(args):
    if (args.schedule, args.source, args.target, args.inputs).count("-") > 1:
        raise ValueError("only one input document can come from standard input")
    if args.format == "inputs" and args.inputs is None:
        raise ValueError("--format inputs requires --inputs")
    if args.format != "inputs" and (
        args.inputs is not None or args.elements_per_chunk is not None
    ):
        raise ValueError("--inputs and --elements-per-chunk require --format inputs")
    result = repair_fabric_plan(
        read_plan(_read(args.schedule)),
        read_composed_fabric(_read(args.source)),
        read_composed_fabric(_read(args.target)),
        replacements=_fabric_replacements(args),
        max_extra_transfers=args.max_extra_transfers,
        max_rounds=args.max_rounds,
        exact_suffix=args.exact_suffix,
        preserve_rounds=args.preserve_rounds,
        fit_prefix=args.fit_prefix,
        timeout_ms=args.timeout_ms,
    )
    if args.format == "inputs":
        width = 1 if args.elements_per_chunk is None else args.elements_per_chunk
        migration = FabricPlanMigration(result.plan, result.rank_mapping)
        document = migration.pack_inputs(_read(args.inputs), elements_per_chunk=width)
    else:
        document = _replan_document(result, details=args.format == "details")
    _write_json(args.output, document)


def _match_topology(args):
    if args.source == args.target == "-":
        raise ValueError("only one topology can come from standard input")
    source, target = (read_topology(_read(path)) for path in (args.source, args.target))
    match = find_topology_isomorphism(source, target, max_states=args.max_states)
    _write_json(args.output, asdict(match))


def _transplant_topology(args):
    if args.schedule == args.target == "-":
        raise ValueError("only one input document can come from standard input")
    plan = read_plan(_read(args.schedule))
    target = read_topology(_read(args.target))
    mapping = args.mapping
    if mapping is None:
        match = find_topology_isomorphism(
            plan.topology, target, max_states=args.max_states
        )
        if match.status == "incomplete":
            raise ValueError(
                "topology matching exhausted the state budget; supply --mapping or increase --max-states"
            )
        if match.mapping is None:
            raise ValueError("topologies are not isomorphic")
        mapping = match.mapping
    _write_json(args.output, plan_document(transplant_plan(plan, target, mapping)))


def _replan_topology(args):
    if args.schedule == args.topology == "-":
        raise ValueError("only one input document can come from standard input")
    result = replan_collective(
        read_plan(_read(args.schedule)),
        read_topology(_read(args.topology)),
        allow_relabel=args.allow_relabel,
        max_extra_transfers=args.max_extra_transfers,
        max_rounds=args.max_rounds,
        max_isomorphism_states=args.max_states,
        exact_suffix=args.exact_suffix,
        preserve_rounds=args.preserve_rounds,
        fit_prefix=args.fit_prefix,
        timeout_ms=args.timeout_ms,
    )
    _write_json(args.output, _replan_document(result, details=args.details))


def _replan_document(result, *, details):
    document = plan_document(result.plan)
    if details:
        document = {
            "plan": document,
            "mode": result.mode,
            "rank_mapping": result.rank_mapping,
            "preserved_rounds": result.preserved_rounds,
            "rerouted_transfers": result.rerouted_transfers,
            "extra_transfers": result.extra_transfers,
            "first_conflict": asdict(result.first_conflict)
            if result.first_conflict
            else None,
        }
        if result.optimality is not None:
            document["optimality"] = asdict(result.optimality)
        if result.prefix_fit is not None:
            document["prefix_fit"] = asdict(result.prefix_fit)
    return document


def _named_request(args, topology, *, chunks=None):
    if chunks is None:
        chunks = 1 if args.chunks is None else args.chunks
    if args.collective in _STOCK_NAMES:
        return stock_request(
            args.collective, topology.ranks, chunks, root=args.root, roots=args.roots
        )
    if args.roots is not None:
        raise ValueError("--roots applies to multiroot collectives")
    return Request(args.collective, chunks, args.root)


def _plan(args):
    if args.topology == args.spec == "-":
        raise ValueError("only one input document can come from standard input")
    topology = read_topology(_read(args.topology))
    request = (
        _named_request(args, topology)
        if args.spec is None
        else read_custom_collective(_read(args.spec))
    )
    plan = compile_plan(
        topology,
        request,
        routing=args.routing,
        max_rounds=args.max_rounds,
        timeout_ms=args.timeout_ms,
    )
    validate(plan)
    _write_json(args.output, plan_document(plan))


def _write_fused(args, trace):
    options = _scratch_export_options(args)
    if args.channels is not None:
        options["channels"] = args.channels
    if args.max_bytes is not None:
        options["max_bytes"] = args.max_bytes
    if args.accumulate_in_output:
        options["accumulate_in_output"] = True
    if args.format == "commscheduler-xml":
        _write(
            args.output,
            export_fused_reduction_xml(
                trace, max_work_items=args.max_work_items, **options
            ),
        )
        return
    if options:
        raise ValueError("fused XML options require --format commscheduler-xml")
    document = (
        fused_reduction_document(trace)
        if args.format == "trace"
        else plan_document(
            expand_fused_reduction(trace, max_work_items=args.max_work_items)
        )
    )
    _write_json(args.output, document)


def _plan_fused(args):
    if args.topology == args.hierarchy == "-":
        raise ValueError("only one input document can come from standard input")
    hosts = read_hierarchy(_read(args.hierarchy)) if args.hierarchy is not None else ()
    trace = compile_fused_reduction(
        read_topology(_read(args.topology)),
        Request(args.collective, args.chunks),
        max_steps=args.max_steps,
        max_wire_rounds=args.max_wire_rounds,
        hosts=hosts,
        max_fabric_transfers=args.max_fabric_transfers,
        timeout_ms=args.timeout_ms,
        max_work_items=args.max_work_items,
    )
    _write_fused(args, trace)


def _check_fused(args):
    trace = read_fused_reduction(_read(args.trace), max_work_items=args.max_work_items)
    _write_json(
        args.output,
        asdict(validate_fused_reduction(trace, max_work_items=args.max_work_items)),
    )


def _export_fused(args):
    trace = read_fused_reduction(_read(args.trace), max_work_items=args.max_work_items)
    _write_fused(args, trace)


def _plan_workload(args):
    source = _read(args.workload)
    limits = {
        "max_rounds": args.max_rounds,
        "max_reductions_per_rank": args.max_reductions_per_rank,
        "timeout_ms": args.timeout_ms,
        "max_work_items": args.max_work_items,
    }
    if args.routing == "joint":
        topology, jobs = read_joint_workload(source, max_work_items=args.max_work_items)
        result = compile_joint_workload(topology, jobs, **limits)
    else:
        jobs = read_workload_jobs(source, max_work_items=args.max_work_items)
        result = compile_workload(jobs, **limits)
    document = (
        plan_document(result.plan)
        if args.format == "schedule"
        else workload_schedule_document(result)
    )
    _write_json(args.output, document)


def _check_workload(args):
    result = read_workload_schedule(
        _read(args.witness), max_work_items=args.max_work_items
    )
    stats = validate_workload(result, max_work_items=args.max_work_items)
    report = asdict(stats)
    if result.routing != "fixed":
        report["routing"] = result.routing
    if result.reserved_jobs:
        report["reserved_jobs"] = result.reserved_jobs
    minimum = None
    if args.reprove_timeout_ms is not None:
        limits = {
            "max_rounds": stats.schedule.rounds,
            "max_reductions_per_rank": result.max_reductions_per_rank,
            "timeout_ms": args.reprove_timeout_ms,
            "max_work_items": args.max_work_items,
        }
        if result.routing == "joint":
            reserved = set(result.reserved_jobs)
            jobs = (
                WorkloadReservation(job, positions)
                if job.name in reserved
                else WorkloadRequest(
                    job.name, job.plan.request, job.release, job.deadline
                )
                for job, positions in zip(result.jobs, result.placements, strict=True)
            )
            optimum = compile_joint_workload(result.plan.topology, jobs, **limits)
        else:
            optimum = compile_workload(result.jobs, **limits)
        minimum = len(optimum.plan.rounds)
        report["minimum_rounds"] = minimum
    if args.format == "schedule":
        if minimum is not None and minimum != stats.schedule.rounds:
            raise ValueError(
                f"workload Plan uses {stats.schedule.rounds} rounds with a proven minimum of {minimum}"
            )
        _write_json(args.output, plan_document(result.plan))
        return
    _write_json(args.output, report)


def _plan_hierarchical(args):
    if args.topology == args.hierarchy == "-":
        raise ValueError("only one input document can come from standard input")
    topology = read_topology(_read(args.topology))
    groups = read_hierarchy(_read(args.hierarchy))
    request = Request(args.collective, args.chunks)
    limits = {
        "max_rounds": args.max_rounds,
        "timeout_ms": args.timeout_ms,
        "max_fabric_transfers": args.max_fabric_transfers,
        "max_work_items": args.max_work_items,
    }
    if args.routing == "exact":
        if args.max_rounds is None:
            raise ValueError("exact hierarchy requires --max-rounds")
        if args.fallback != "global":
            raise ValueError("--fallback applies to hierarchical alltoall")
        result = compile_exact_hierarchical_reduction(
            topology,
            request,
            groups,
            **{name: value for name, value in limits.items() if value is not None},
        )
        document = plan_document(result.plan)
        if args.format == "report":
            document = {
                "format": "commscheduler.hierarchical-reduction/v2",
                "status": result.status,
                "stop_reason": result.stop_reason,
                "minimum_rounds": len(result.plan.rounds),
                "fabric_lower_bound": result.fabric_lower_bound,
                "fabric_upper_bound": len(result.handoffs),
                "handoffs": [asdict(handoff) for handoff in result.handoffs],
                "hierarchy": {
                    "format": HIERARCHY_FORMAT,
                    "groups": [asdict(group) for group in groups],
                },
                "limits": limits
                | {
                    "timeout_ms": DEFAULT_EXACT_TIMEOUT_MS
                    if args.timeout_ms is None
                    else args.timeout_ms,
                    "max_work_items": DEFAULT_HIERARCHICAL_WORK_ITEMS
                    if args.max_work_items is None
                    else args.max_work_items,
                },
                "plan": document,
            }
    else:
        if (
            any(value is not None for value in limits.values())
            or args.format == "report"
        ):
            raise ValueError(
                "hierarchical search limits and reports require --routing exact"
            )
        document = plan_document(
            compile_hierarchical_plan(topology, request, groups, fallback=args.fallback)
        )
    _write_json(args.output, document)


def _check_hierarchical(args):
    if args.schedule == args.hierarchy == "-":
        raise ValueError("only one input document can come from standard input")
    plan = read_plan(_read(args.schedule))
    groups = read_hierarchy(_read(args.hierarchy))
    handoffs = validate_hierarchical_reduction(plan, groups)
    _write_json(
        args.output,
        {
            "rounds": len(plan.rounds),
            "fabric_transfers": len(handoffs),
            "handoffs": [asdict(handoff) for handoff in handoffs],
        },
    )


def _plan_distributed(args):
    if (args.topology, args.hierarchy, args.fabric, args.local_template).count("-") > 1:
        raise ValueError("only one input document can come from standard input")
    if args.fabric is None:
        if args.hierarchy is None:
            raise ValueError("--topology requires --hierarchy")
        topology = read_topology(_read(args.topology))
        hosts = read_hierarchy(_read(args.hierarchy))
    else:
        if args.hierarchy is not None:
            raise ValueError("--hierarchy requires --topology")
        fabric = read_composed_fabric(_read(args.fabric))
        topology, hosts = fabric.topology, fabric.groups
    template = read_plan(_read(args.local_template)) if args.local_template else None
    result = compile_distributed_alltoall(
        topology,
        hosts,
        chunks=args.chunks,
        local_template=template,
        mode=args.mode,
        allow_relay=args.allow_relay,
        max_work_items=args.max_work_items,
        max_rounds=args.max_rounds,
        timeout_ms=args.timeout_ms,
    )
    document = (
        distributed_alltoall_document(result)
        if args.format == "witness"
        else plan_document(result.plan)
    )
    _write_json(args.output, document)


def _check_distributed(args):
    result = read_distributed_alltoall(
        _read(args.witness), max_work_items=args.max_work_items
    )
    if args.format == "schedule":
        _write_json(args.output, plan_document(result.plan))
        return
    _write_json(
        args.output,
        {
            "mode": result.mode,
            "routes": len(result.routes),
            "schedule": asdict(validate(result.plan)),
        },
    )


def _analysis_request(args):
    if args.topology == args.spec == "-":
        raise ValueError("only one input document can come from standard input")
    topology = read_topology(_read(args.topology))
    return topology, _collective_request(args, topology)


def _collective_request(args, topology):
    if args.spec is None:
        return _named_request(args, topology)
    if args.chunks is not None or args.root is not None or args.roots is not None:
        raise ValueError("--chunks, --root, and --roots apply to built-in collectives")
    return read_custom_collective(_read(args.spec))


def _read_variants(variants, reader, *other_inputs):
    names = [name for name, _ in variants]
    if len(set(names)) != len(names):
        raise ValueError("variant names must be unique")
    if (*other_inputs, *(path for _, path in variants)).count("-") > 1:
        raise ValueError("only one input document can come from standard input")
    return {name: reader(_read(path)) for name, path in variants}


def _intersect_variants(args):
    variants = _read_variants(args.variant, read_topology)
    _write_json(args.output, topology_document(intersect_topologies(variants)))


def _inspect_variants(args):
    report = inspect_variant_topologies(_read_variants(args.variant, read_topology))
    _write_json(
        args.output,
        {
            "format": "commscheduler.topology-variant-report/v1",
            "topology": topology_document(report.topology),
            "link_limits": [asdict(limit) for limit in report.link_limits],
            "missing_links": [asdict(link) for link in report.missing_links],
            "group_limits": [asdict(limit) for limit in report.group_limits],
        },
    )


def _plan_variants(args):
    variants = _read_variants(args.variant, read_topology, args.spec)
    request = _collective_request(args, next(iter(variants.values())))
    plan = plan_for_variants(
        variants,
        request,
        routing=args.routing,
        max_rounds=args.max_rounds,
        timeout_ms=args.timeout_ms,
    )
    _write_json(args.output, plan_document(plan))


def _check_variants(args):
    variants = _read_variants(args.variant, read_topology, args.schedule)
    plan = read_plan(_read(args.schedule))
    reports = validate_across_variants(plan, variants)
    _write_json(
        args.output,
        {
            "format": "commscheduler.variant-verification/v1",
            "by_variant": {name: asdict(stats) for name, stats in reports.items()},
        },
    )


def _bounds_document(result):
    return {
        "format": "commscheduler.bounds/v2",
        "rounds": result.rounds,
        "network_steps": result.network_steps,
        "transfer_cost": result.transfer_cost,
        **asdict(result),
    }


def _bounds_variants(args):
    variants = _read_variants(args.variant, read_topology, args.spec)
    request = _collective_request(args, next(iter(variants.values())))
    result = certify_variant_bounds(
        variants, request, max_work_items=args.max_work_items
    )
    _write_json(
        args.output,
        {
            "format": "commscheduler.variant-bounds/v1",
            "common": _bounds_document(result.common),
            "by_variant": {
                name: _bounds_document(bounds) for name, bounds in result.by_variant
            },
        },
    )


def _bounds(args):
    topology, request = _analysis_request(args)
    result = certify_bounds(topology, request, max_work_items=args.max_work_items)
    _write_json(args.output, _bounds_document(result))


def _frontier(args):
    topology, request = _analysis_request(args)
    frontier = compile_pareto_frontier(
        topology, request, max_rounds=args.max_rounds, timeout_ms=args.timeout_ms
    )
    _write_json(
        "-",
        {
            "complete": frontier.complete,
            "max_rounds": frontier.max_rounds,
            "proven_through": frontier.proven_through,
            "termination": frontier.termination,
            "detail": frontier.detail,
            "points": [
                {
                    "rounds": point.rounds,
                    "transfers": point.transfers,
                    "plan": plan_document(point.plan),
                }
                for point in frontier.points
            ],
        },
    )


def _cost_size(args):
    return {
        "count": args.count,
        "elements_per_chunk": args.elements_per_chunk,
        "element_bytes": args.element_bytes,
        "max_work_items": args.max_work_items,
    }


def _estimate_cost(args):
    if args.schedule == args.profile == "-":
        raise ValueError("only one input document can come from standard input")
    profile = read_performance_profile(_read(args.profile))
    plan = read_plan(_read(args.schedule))
    cost = estimate_plan_cost(plan, profile, **_cost_size(args))
    _write_json(
        args.output,
        {
            "format": "commscheduler.plan-cost/v2",
            "model": "synchronous-alpha-beta",
            **asdict(cost),
        },
    )


def _select_plan(args):
    if (*args.schedules, args.profile).count("-") > 1:
        raise ValueError("only one input document can come from standard input")
    profile = read_performance_profile(_read(args.profile))
    plans = (read_plan(_read(path)) for path in args.schedules)
    selection = select_plan_by_cost(plans, profile, **_cost_size(args))
    if args.format == "schedule":
        if selection.plan is None:
            raise ValueError("no candidate plan is aligned to the call count")
        document = plan_document(selection.plan)
    else:
        document = {
            "format": "commscheduler.cost-selection/v2",
            "model": "synchronous-alpha-beta",
            "selected_index": selection.selected_index,
            "candidates": [
                {"source": source, **asdict(candidate)}
                for source, candidate in zip(
                    args.schedules, selection.candidates, strict=True
                )
            ],
        }
    _write_json(args.output, document)


def _variant_cost_document(estimate):
    if estimate is None:
        return None
    return {
        "worst_duration_ns": estimate.worst_duration_ns,
        "limiting_variants": estimate.limiting_variants,
        "by_variant": {name: asdict(cost) for name, cost in estimate.by_variant},
    }


def _estimate_variant_cost(args):
    profiles = _read_variants(args.variant, read_performance_profile, args.schedule)
    plan = read_plan(_read(args.schedule))
    estimate = estimate_variant_costs(plan, profiles, **_cost_size(args))
    _write_json(
        args.output,
        {
            "format": "commscheduler.variant-cost/v1",
            "model": "synchronous-alpha-beta",
            **_variant_cost_document(estimate),
        },
    )


def _select_variant_plan(args):
    profiles = _read_variants(args.variant, read_performance_profile, *args.schedules)
    plans = (read_plan(_read(path)) for path in args.schedules)
    selected = select_variant_plan(plans, profiles, **_cost_size(args))
    if args.format == "schedule":
        if selected.plan is None:
            raise ValueError(
                "no candidate plan is compatible with every fabric and the call count"
            )
        document = plan_document(selected.plan)
    else:
        document = {
            "format": "commscheduler.variant-cost-selection/v1",
            "model": "synchronous-alpha-beta",
            "selected_index": selected.selected_index,
            "candidates": [
                {
                    "source": path,
                    "estimate": _variant_cost_document(candidate.estimate),
                    "incompatible": candidate.incompatible,
                }
                for path, candidate in zip(
                    args.schedules, selected.candidates, strict=True
                )
            ],
        }
    _write_json(args.output, document)


def _propose_variant_plans(args):
    profiles = _read_variants(args.variant, read_performance_profile, args.spec)
    request = _collective_request(args, next(iter(profiles.values())).topology)
    routes = propose_variant_plans(
        profiles,
        request,
        count=args.count,
        elements_per_chunk=args.elements_per_chunk,
        element_bytes=args.element_bytes,
    )
    selected = select_variant_plan(
        (route.plan for route in routes), profiles, **_cost_size(args)
    )
    if args.format == "schedule":
        if selected.plan is None:
            raise ValueError("no generated candidate can be priced on every fabric")
        document = plan_document(selected.plan)
    else:
        document = {
            "format": "commscheduler.variant-route-candidates/v1",
            "model": "synchronous-alpha-beta",
            "selected_index": selected.selected_index,
            "candidates": [
                {
                    "plan": plan_document(route.plan),
                    "from_common_topology": route.from_common_topology,
                    "profile_names": route.profile_names,
                    "estimate": _variant_cost_document(priced.estimate),
                    "incompatible": priced.incompatible,
                }
                for route, priced in zip(routes, selected.candidates, strict=True)
            ],
        }
    _write_json(args.output, document)


def _select_variant_portfolio(args):
    names = [name for name, _ in args.candidate]
    if len(set(names)) != len(names):
        raise ValueError("candidate names must be unique")
    profiles = _read_variants(
        args.variant, read_performance_profile, *(path for _, path in args.candidate)
    )
    plans = {name: read_plan(_read(path)) for name, path in args.candidate}
    size = _cost_size(args)
    selected = select_variant_portfolio(
        plans, profiles, max_plans=args.max_plans, **size
    )
    if args.format == "deployment":
        if selected.status != "optimal":
            raise ValueError(
                f"variant portfolio is {selected.status}; use report format for details"
            )
        deployment = build_variant_deployment(selected, profiles, **size)
        document = variant_deployment_document(deployment)
    else:
        document = {
            "format": "commscheduler.variant-portfolio-selection/v1",
            "status": selected.status,
            "max_plans": selected.max_plans,
            "selected": selected.selected,
            "worst_duration_ns": selected.worst_duration_ns,
            "assignments": {
                assignment.variant: {
                    "candidate": assignment.candidate,
                    "duration_ns": assignment.duration_ns,
                }
                for assignment in selected.assignments
            },
            "candidates": {
                candidate.name: [asdict(quote) for quote in candidate.quotes]
                for candidate in selected.candidates
            },
            "uncovered_variants": selected.uncovered_variants,
            "detail": selected.detail,
        }
    _write_json(args.output, document)


def _cost_layout_request(args, topology):
    chunks = args.chunks
    if args.spec is None:
        request = _named_request(args, topology, chunks=chunks[0] if chunks else 1)
        if isinstance(request, CustomRequest):
            if chunks and len(chunks) > 1:
                raise ValueError(
                    "multiple chunk counts apply to built-in request layouts"
                )
            chunks = None
    else:
        if chunks is not None or args.root is not None or args.roots is not None:
            raise ValueError("--spec supplies the entire collective layout")
        request = read_custom_collective(_read(args.spec))
    return request, chunks


def _cost_request(args):
    if args.profile == args.spec == "-":
        raise ValueError("only one input document can come from standard input")
    profile = read_performance_profile(_read(args.profile))
    request, chunks = _cost_layout_request(args, profile.topology)
    return request, profile, chunks


def _solve_cost(args):
    request, profile, chunks = _cost_request(args)
    result = synthesize_plan_by_cost(
        request,
        profile,
        max_rounds=args.max_rounds,
        timeout_ms=args.timeout_ms,
        chunk_counts=chunks,
        **_cost_size(args),
    )
    if args.format == "schedule":
        if result.status != "optimal":
            raise ValueError(
                f"cost synthesis is {result.status}; use report format for proof details"
            )
        document = plan_document(result.plan)
    else:
        document = {
            "format": "commscheduler.cost-synthesis/v2",
            "model": "synchronous-alpha-beta",
            "status": result.status,
            "max_rounds": result.max_rounds,
            "lower_bound_ns": result.lower_bound_ns,
            "plan": plan_document(result.plan) if result.plan is not None else None,
            "cost": asdict(result.cost) if result.cost is not None else None,
            "proofs": [asdict(proof) for proof in result.proofs],
        }
    _write_json(args.output, document)


def _solve_variant_cost(args):
    profiles = _read_variants(
        args.variant, read_performance_profile, args.spec, args.initial_plan
    )
    request, chunks = _cost_layout_request(args, next(iter(profiles.values())).topology)
    options = {
        "max_rounds": args.max_rounds,
        "timeout_ms": args.timeout_ms,
        **_cost_size(args),
    }
    if args.initial_plan is None:
        result = synthesize_variant_layouts_by_cost(
            request, profiles, chunk_counts=chunks, **options
        )
        proofs = result.proofs
    else:
        if chunks is not None and len(chunks) > 1:
            raise ValueError("--initial-plan requires a single chunk layout")
        result = synthesize_variant_plan_by_cost(
            request,
            profiles,
            initial_plan=read_plan(_read(args.initial_plan)),
            **options,
        )
        proofs = (
            CostProof(
                request.chunks if isinstance(request, Request) else None,
                result.status,
                result.lower_bound_ns,
                result.upper_bound_ns,
                result.detail,
            ),
        )
    if args.format == "schedule":
        if result.status != "optimal":
            raise ValueError(
                f"variant cost synthesis is {result.status}; use report format for proof details"
            )
        document = plan_document(result.plan)
    else:
        document = {
            "format": "commscheduler.variant-cost-synthesis/v1",
            "model": "synchronous-alpha-beta",
            "status": result.status,
            "max_rounds": result.max_rounds,
            "lower_bound_ns": result.lower_bound_ns,
            "upper_bound_ns": result.upper_bound_ns,
            "plan": plan_document(result.plan) if result.plan is not None else None,
            "cost": _variant_cost_document(result.cost),
            "proofs": [asdict(proof) for proof in proofs],
            "detail": result.detail,
        }
    _write_json(args.output, document)


def _solve_portfolio(args):
    request, profile, chunks = _cost_request(args)
    portfolio = synthesize_cost_portfolio(
        request,
        profile,
        message_bytes=args.message_bytes,
        element_bytes=args.element_bytes,
        max_rounds=args.max_rounds,
        timeout_ms=args.timeout_ms,
        chunk_counts=chunks,
        max_work_items=args.max_work_items,
    )
    _write_json(args.output, cost_portfolio_document(portfolio))


def _check_portfolio(args):
    portfolio = read_cost_portfolio(
        _read(args.portfolio), max_work_items=args.max_work_items
    )
    proof = None
    if args.reprove_timeout_ms is not None:
        proof = asdict(
            verify_cost_portfolio(
                portfolio,
                timeout_ms=args.reprove_timeout_ms,
                max_work_items=args.max_work_items,
            )
        )
    _write_json(
        args.output,
        {
            "points": [
                {"message_bytes": point.message_bytes, "status": point.status}
                for point in portfolio.points
            ],
            "verified_plans": len(portfolio.plans),
            "fresh_proof": proof,
        },
    )


def _select_portfolio(args):
    portfolio = read_cost_portfolio(
        _read(args.portfolio), max_work_items=args.max_work_items
    )
    plan = select_portfolio_plan(portfolio, args.message_bytes)
    if plan is None:
        raise ValueError(f"no proven portfolio plan at {args.message_bytes} bytes")
    _write_json(args.output, plan_document(plan))


def _export_portfolio_catalog(args):
    portfolio = read_cost_portfolio(
        _read(args.portfolio), max_work_items=args.max_work_items
    )
    manifest, assets = export_cost_portfolio_catalog(
        portfolio,
        channels=args.channels,
        dtypes=tuple(args.dtype) if args.dtype is not None else None,
        max_work_items=args.max_work_items,
        **_scratch_export_options(args),
    )
    output = Path(args.directory)
    output.mkdir()
    written = []
    try:
        for name, xml in assets.items():
            path = output / name
            with path.open("xb") as stream:
                written.append(path)
                stream.write(xml)
        _write_json(output / "catalog.json", manifest)
    except OSError:
        for path in written:
            path.unlink(missing_ok=True)
        output.rmdir()
        raise


def _check(args):
    plan = read_plan(_read(args.schedule))
    if args.capacity_report:
        stats, detail = validate_with_capacity(plan)
        report = {**asdict(stats), "capacity": detail}
    else:
        report = asdict(validate(plan))
    group_peaks = report.pop("capacity_group_peaks")
    if group_peaks:
        report["capacity_group_peaks"] = dict(group_peaks)
    _write_json(args.output, report)


def _compare_plans(args):
    if args.baseline == "-" and args.candidate == "-":
        raise ValueError("only one schedule can come from standard input")
    baseline = read_plan(_read(args.baseline))
    candidate = read_plan(_read(args.candidate))
    _write_json(args.output, compare_plans(baseline, candidate))


def _lower_broadcast(args):
    plan = broadcast_as_custom_plan(read_plan(_read(args.schedule)))
    _write_json(args.output, plan_document(plan))


def _check_custom_launch(args):
    if args.schedule == args.xml == "-":
        raise ValueError("only one input document can come from standard input")
    plan = read_plan(_read(args.schedule))
    validate(plan)
    report = inspect_custom_launch(
        _runtime_program(args.xml, allow_input_writes=args.allow_input_writes),
        plan.request,
        count=args.count,
        dtype=args.dtype,
        topology=plan.topology,
        allow_input_writes=args.allow_input_writes,
    )
    _write_json(
        args.output,
        {
            "format": "commscheduler.custom-launch/v1",
            "entry_point": "ncclCustomCollective",
            "reduction_op": "ncclSum",
            **asdict(report),
        },
    )


def _check_stock_launch(args):
    if args.xml == args.topology == "-":
        raise ValueError("only one input document can come from standard input")
    query = _catalog_query(args)
    catalog_fields = {}
    if args.catalog is None:
        program = _runtime_program(
            args.xml, allow_input_writes=query.allow_input_writes
        )
    else:
        catalog = load_runtime_catalog(args.catalog)
        entry = catalog.select(query)
        if entry is None:
            raise ValueError("no stock catalog program is compatible with this call")
        program = entry.program
        (communicator,) = catalog_scratch(catalog, ranks=query.ranks)
        catalog_fields = {
            "catalog_entry": entry.id,
            "catalog_registered_scratch_bytes": [
                rank.reserved_bytes for rank in communicator.by_rank
            ],
        }
    launch = inspect_stock_launch(program, query)
    _write_json(
        args.output,
        {"format": "commscheduler.stock-launch/v1", **asdict(launch), **catalog_fields},
    )


def _replay(args):
    if (args.schedule, args.inputs, args.binary_inputs, args.xml, args.padded).count(
        "-"
    ) > 1:
        raise ValueError("only one input document can come from standard input")
    plan = read_plan(_read(args.schedule))
    binary = None
    dtype, width = args.dtype, args.elements_per_chunk
    if args.binary_inputs is None:
        inputs = _read(args.inputs)
        width = 1 if width is None else width
    else:
        if args.binary_inputs == "-":
            raise ValueError(
                "a binary buffer manifest requires a path for its relative assets"
            )
        binary = load_rank_buffers(args.binary_inputs, max_values=args.max_work_items)
        if dtype is not None and dtype != binary.dtype:
            raise ValueError(
                "requested datatype differs from the binary input manifest"
            )
        if width is not None and width != binary.elements_per_chunk:
            raise ValueError(
                "requested chunk width differs from the binary input manifest"
            )
        dtype, width = binary.dtype, binary.elements_per_chunk
        _element_bytes(dtype, args.element_bytes)
        inputs = binary.values
    options = {
        "elements_per_chunk": width,
        "dtype": dtype,
        "max_work_items": args.max_work_items,
    }
    if args.binary_output is not None and dtype is None:
        raise ValueError("binary output requires a datatype")
    if args.output_byte_order is not None and args.binary_output is None:
        raise ValueError("output byte order requires a binary output directory")
    if args.xml is None and args.padded is None:
        result = replay_plan(plan, inputs, **options)
        values = result.values
    else:
        if args.padded is None:
            layout = None
            runtime = _runtime_program(
                args.xml, allow_input_writes=args.allow_input_writes
            )
        else:
            layout, runtime = _read_padded_artifact(_read(args.padded))
        result = verify_runtime_replay(
            plan,
            runtime,
            inputs,
            layout=layout,
            element_bytes=args.element_bytes,
            allow_input_writes=args.allow_input_writes,
            **options,
        )
        values = result.runtime.values
    report = asdict(result)
    if dtype is not None:
        report["dtype"] = dtype
    if binary is not None:
        report["input_byte_order"] = binary.byte_order
    if args.binary_output is not None:
        directory = Path(args.binary_output)
        if args.output != "-":
            output_path = Path(args.output).resolve()
            root = directory.resolve()
            reserved = {
                "buffers.json",
                ".buffers.json.tmp",
                *(f"rank-{rank}.bin" for rank in range(len(values))),
            }
            if output_path == root or (
                output_path.parent == root and output_path.name in reserved
            ):
                raise ValueError(
                    "the replay report path conflicts with the binary output"
                )
        order = args.output_byte_order or (
            "little" if binary is None else binary.byte_order
        )
        buffers = RankBuffers(dtype, order, width, values)
        report["binary_manifest"] = str(
            write_rank_buffers(buffers, directory, max_values=args.max_work_items)
        )
    _write_json(args.output, report)


def _expand(args):
    plan = expand_plan_instances(
        read_plan(_read(args.schedule)),
        args.instances,
        layout=args.layout,
        max_work_items=args.max_work_items,
    )
    _write_json(args.output, plan_document(plan))


def _plan_pipeline(args):
    plan = read_plan(_read(args.schedule))
    pipeline = compile_pipeline(
        plan,
        max_interval=args.max_interval,
        max_latency=args.max_latency,
        preserve_rounds=args.preserve_rounds,
        max_reductions_per_rank=args.max_reductions_per_rank,
        timeout_ms=args.timeout_ms,
        max_work_items=args.max_work_items,
    )
    _write_json(args.output, pipeline_document(pipeline))


def _solve_pipeline(args):
    topology, request = _analysis_request(args)
    pipeline = synthesize_pipeline(
        topology,
        request,
        max_interval=args.max_interval,
        max_latency=args.max_latency,
        max_reductions_per_rank=args.max_reductions_per_rank,
        timeout_ms=args.timeout_ms,
        max_work_items=args.max_work_items,
    )
    _write_json(args.output, pipeline_document(pipeline))


def _check_pipeline(args):
    pipeline = read_pipeline(_read(args.pipeline), max_work_items=args.max_work_items)
    stats = validate_pipeline(pipeline, max_work_items=args.max_work_items)
    report = asdict(stats)
    if pipeline.routing != "fixed":
        report["routing"] = pipeline.routing
    if args.reprove_timeout_ms is not None:
        bounds = {
            "max_interval": stats.interval,
            "max_latency": stats.latency,
            "max_reductions_per_rank": pipeline.max_reductions_per_rank,
            "timeout_ms": args.reprove_timeout_ms,
            "max_work_items": args.max_work_items,
        }
        if pipeline.routing == "joint":
            proven = synthesize_pipeline(
                pipeline.plan.topology, pipeline.plan.request, **bounds
            )
        else:
            proven = compile_pipeline(
                pipeline.plan, preserve_rounds=pipeline.preserve_rounds, **bounds
            )
        report["minimum_interval"] = proven.interval
        report["minimum_latency"] = max(proven.positions, default=-1) + 1
    _write_json(args.output, report)


def _expand_pipeline(args):
    pipeline = read_pipeline(_read(args.pipeline), max_work_items=args.max_work_items)
    expanded = materialize_pipeline(
        pipeline, args.instances, max_work_items=args.max_work_items
    )
    document = (
        workload_schedule_document(expanded)
        if args.format == "witness"
        else plan_document(expanded.plan)
    )
    _write_json(args.output, document)


def _compose(args):
    if (*args.schedules, args.spec).count("-") > 1:
        raise ValueError("only one input document can come from standard input")
    stages = tuple(read_plan(_read(path)) for path in args.schedules)
    request = (
        read_custom_collective(_read(args.spec)) if args.spec is not None else None
    )
    plan = compose_plans(stages, request=request, max_work_items=args.max_work_items)
    _write_json(args.output, plan_document(plan))


def _runtime_xml_document(path):
    if path == "-":
        return sys.stdin.buffer.read(MAX_XML_BYTES + 1)
    with Path(path).open("rb") as stream:
        return stream.read(MAX_XML_BYTES + 1)


def _runtime_program(path, *, allow_input_writes=False):
    return read_commscheduler_xml(
        _runtime_xml_document(path), allow_input_writes=allow_input_writes
    )


def _runtime(args):
    if (args.xml, args.spec, args.inputs).count("-") > 1:
        raise ValueError("only one input document can come from standard input")
    program = _runtime_program(args.xml, allow_input_writes=args.allow_input_writes)
    request = (
        read_custom_collective(_read(args.spec)) if args.spec is not None else None
    )
    if args.inputs is None:
        result = validate_runtime_program(program, request=request)
    else:
        result = replay_runtime_program(program, _read(args.inputs), request=request)
    _write_json(args.output, asdict(result))


def _relabel_xml(args):
    if (args.xml, args.spec, *(args.fabric or ())).count("-") > 1:
        raise ValueError("only one input document can come from standard input")
    if args.replace_device and not args.fabric:
        raise ValueError("--replace-device requires --fabric")
    request = (
        read_custom_collective(_read(args.spec)) if args.spec is not None else None
    )
    document = _runtime_xml_document(args.xml)
    if args.fabric:
        source, target = (read_composed_fabric(_read(path)) for path in args.fabric)
        result = migrate_fabric_xml(
            document,
            source,
            target,
            replacements=_fabric_replacements(args),
            request=request,
            allow_input_writes=args.allow_input_writes,
            split_batches=args.split_batches,
            split_crossings=args.split_crossings,
        )
    else:
        result = relabel_commscheduler_xml(
            document,
            args.mapping,
            request=request,
            allow_input_writes=args.allow_input_writes,
            split_batches=args.split_batches,
            split_crossings=args.split_crossings,
        )
    if args.format == "xml":
        _write(args.output, result.xml)
    else:
        _write_json(
            args.output,
            {
                "format": "commscheduler.runtime-rank-migration/v1",
                "source_to_target": result.source_to_target,
                "target_to_source": result.target_to_source,
                "split_instructions": result.split_instructions,
                "allow_input_writes": args.allow_input_writes,
                "xml": result.xml,
                "spec": (
                    custom_collective_document(result.request)
                    if result.request is not None
                    else None
                ),
            },
        )


def _catalog_query(args):
    if args.dtype is None and args.element_bytes is None:
        raise ValueError("provide --element-bytes or --dtype")
    request = (
        read_custom_collective(_read(args.spec)) if args.spec is not None else None
    )
    topology = (
        read_topology(_read(args.topology)) if args.topology is not None else None
    )
    return CatalogQuery(
        args.collective,
        args.ranks,
        args.count,
        _element_bytes(args.dtype, args.element_bytes),
        inplace=args.inplace,
        request=request,
        topology=topology,
        protocol=args.protocol,
        allow_input_writes=args.allow_input_writes,
        dtype=args.dtype,
    )


def _rank_limits(args):
    limits = {}
    for rank, size in args.rank_limit:
        if rank in limits:
            raise ValueError(f"duplicate scratch limit for rank {rank}")
        limits[rank] = size
    return limits or None


def _compact_catalog(args):
    write_compact_catalog(
        args.catalog,
        args.directory,
        max_scratch_bytes=args.max_scratch_bytes,
        rank_limits=_rank_limits(args),
    )


def _relocate_catalog(args):
    if args.source == args.target == "-":
        raise ValueError("only one fabric can come from standard input")
    source, target = (
        read_composed_fabric(_read(path)) for path in (args.source, args.target)
    )
    result = migrate_fabric_catalog(
        args.catalog,
        source,
        target,
        replacements=_fabric_replacements(args),
        split_batches=args.split_batches,
        split_crossings=args.split_crossings,
    )
    ready = result.write(args.directory)
    _write_json(
        "-",
        {
            "format": "commscheduler.runtime-catalog-migration/v1",
            "catalog": str(ready),
            "source_to_target": result.source_to_target,
            "target_to_source": result.target_to_source,
            "entries": {
                entry.id: {
                    "sha256": entry.sha256,
                    "split_instructions": result.programs[entry.id].split_instructions,
                }
                for entry in result.catalog.entries
            },
        },
    )


def _export_native_config(args):
    _native_config_report(write_native_config(args.catalog, args.directory))


def _verify_native_config(args):
    _native_config_report(verify_native_config(args.catalog, args.config))


def _native_config_report(result):
    _write_json(
        "-",
        {
            "format": "commscheduler.native-config/v1",
            "config": str(result.path),
            "registrations": [asdict(entry) for entry in result.registrations],
        },
    )


def _catalog_memory(args):
    report = args.analyze(
        load_runtime_catalog(args.catalog),
        ranks=args.ranks,
        max_scratch_bytes=args.max_scratch_bytes,
        rank_limits=_rank_limits(args),
    )
    _write_json("-", report)
    if not report["fits"]:
        raise SystemExit(1)


def _select_runtime(args):
    if args.spec == args.topology == "-":
        raise ValueError("only one input document can come from standard input")
    query = _catalog_query(args)
    catalog = load_runtime_catalog(args.catalog)
    matches = catalog.inspect(query)
    selected = next(
        (entry for entry, match in zip(catalog.entries, matches) if match.selected),
        None,
    )
    report = {
        "message_bytes": query.message_bytes,
        "selection_count": query.selection_count,
        "selection_unit": query.selection_unit,
        "selected": (
            {"id": selected.id, "asset": selected.asset, "sha256": selected.sha256}
            if selected is not None
            else None
        ),
        "matches": [asdict(match) for match in matches],
    }
    if query.dtype is not None:
        report["dtype"] = query.dtype.value
    _write_json("-", report)


def _replay_message(args):
    if (args.xml, args.spec, args.topology, args.inputs).count("-") > 1:
        raise ValueError("only one input document can come from standard input")
    query = _catalog_query(args)
    source = (
        load_runtime_catalog(args.catalog)
        if args.catalog is not None
        else _runtime_program(args.xml, allow_input_writes=args.allow_input_writes)
    )
    result = replay_runtime_message(
        source, query, _read(args.inputs), max_work_items=args.max_work_items
    )
    report = asdict(result)
    if query.dtype is not None:
        report["dtype"] = query.dtype.value
    _write_json("-", report)


def _runtime_traffic(args):
    if (args.xml, args.spec, args.topology).count("-") > 1:
        raise ValueError("only one input document can come from standard input")
    query = _catalog_query(args)
    entry_id = None
    if args.catalog is None:
        program = _runtime_program(
            args.xml, allow_input_writes=query.allow_input_writes
        )
    else:
        entry = load_runtime_catalog(args.catalog).select(query)
        if entry is None:
            raise ValueError("no catalog program is compatible with this call")
        program, entry_id = entry.program, entry.id
    traffic = inspect_runtime_traffic(program, query)
    _write_json(
        args.output,
        {
            "format": "commscheduler.runtime-traffic/v1",
            "catalog_entry": entry_id,
            "total_payload_bytes": traffic.total_payload_bytes,
            **asdict(traffic),
        },
    )


def _scratch_export_options(args):
    return {
        key: value
        for key, value in (
            ("reuse_scratch", args.reuse_scratch or None),
            ("exact_scratch", args.exact_scratch or None),
            ("max_scratch_slots", args.max_scratch_slots),
            ("max_scratch_bytes", args.max_scratch_bytes),
            ("scratch_timeout_ms", args.scratch_timeout_ms),
        )
        if value is not None
    }


def _xml_content(plan, args):
    options = _scratch_export_options(args)
    if args.channels is not None:
        options["channels"] = args.channels
    if args.max_bytes is not None:
        options["max_bytes"] = args.max_bytes
    if args.protocol is not None:
        options["protocol"] = args.protocol
    if args.inplace:
        options["inplace"] = True
    if args.batch:
        options["batch"] = True
    if args.compact:
        options["compact"] = True
    return export_commscheduler_xml(plan, **options)


def _check_xml_options(args):
    if args.format == "commscheduler-xml":
        return
    if args.max_scratch_bytes is not None:
        raise ValueError("--max-scratch-bytes requires commscheduler-xml format")
    if args.exact_scratch or args.scratch_timeout_ms is not None:
        raise ValueError(
            "--exact-scratch and --scratch-timeout-ms require commscheduler-xml format"
        )
    if args.reuse_scratch or args.max_scratch_slots is not None:
        raise ValueError(
            "--reuse-scratch and --max-scratch-slots require commscheduler-xml format"
        )
    if args.channels is not None or args.max_bytes is not None or args.compact:
        raise ValueError(
            "--channels, --max-bytes, and --compact require commscheduler-xml format"
        )
    if args.protocol is not None:
        raise ValueError("--protocol requires commscheduler-xml format")
    if args.inplace:
        raise ValueError("--inplace requires commscheduler-xml format")
    if args.batch:
        raise ValueError("--batch requires commscheduler-xml format")


def _compile(args):
    if args.topology == args.program == "-":
        raise ValueError("only one input document can come from standard input")
    _check_xml_options(args)
    plan = compile_program(
        read_topology(_read(args.topology)),
        read_program(_read(args.program)),
        scheduling=args.scheduling,
        max_rounds=args.max_rounds,
        timeout_ms=args.timeout_ms,
    )
    if args.format == "commscheduler-xml":
        _write(args.output, _xml_content(plan, args))
    else:
        _write_json(args.output, plan_document(plan))


def _export(args):
    plan = read_plan(_read(args.schedule))
    _check_xml_options(args)
    if args.format == "commscheduler-xml":
        content = _xml_content(plan, args)
    else:
        validate(plan)
        render = export_csv if args.format == "csv" else export_dot
        content = render(plan)
    _write(args.output, content)


def _export_padded(args):
    plan = read_plan(_read(args.schedule))
    if not isinstance(plan.request, CustomRequest):
        raise TypeError("padding requires a Plan with a CustomRequest")
    padded = pad_custom_plan(plan, max_work_items=args.max_work_items)
    program = (
        {"kind": "host", "plan": plan_document(padded.plan)}
        if padded.layout.host_only
        else {"kind": "xml", "text": _xml_content(padded.plan, args)}
    )
    _write_json(
        args.output,
        {
            "format": "commscheduler.padded-runtime/v2",
            "layout": padded_layout_document(padded.layout),
            "program": program,
        },
    )


def _read_padded_artifact(data):
    if (
        not isinstance(data, dict)
        or set(data) != {"format", "layout", "program"}
        or data["format"] != "commscheduler.padded-runtime/v2"
    ):
        raise ValueError("expected an commscheduler.padded-runtime/v2 object")
    layout = read_padded_layout(data["layout"])
    program = data["program"]
    if not isinstance(program, dict):
        raise TypeError("padded artifact program must be an object")
    if (
        layout.host_only
        and set(program) == {"kind", "plan"}
        and program["kind"] == "host"
    ):
        source = read_plan(program["plan"])
    elif (
        not layout.host_only
        and set(program) == {"kind", "text"}
        and program["kind"] == "xml"
    ):
        source = read_commscheduler_xml(program["text"])
    else:
        raise ValueError("padded artifact program kind does not match its layout")
    return layout, source


def _replay_padded(args):
    if args.artifact == args.inputs == "-":
        raise ValueError("only one input document can come from standard input")
    layout, source = _read_padded_artifact(_read(args.artifact))
    result = replay_padded_message(
        layout,
        source,
        _read(args.inputs),
        elements_per_chunk=args.elements_per_chunk,
        element_bytes=args.element_bytes,
        max_work_items=args.max_work_items,
    )
    _write_json(args.output, asdict(result))


def _catalog_budget_arguments(parser, rank_requirement):
    parser.add_argument("catalog", type=Path, help="local runtime catalog JSON")
    parser.add_argument(
        "--max-scratch-bytes", type=int, help="cap registration on each rank"
    )
    parser.add_argument(
        "--rank-limit",
        type=int,
        nargs=2,
        metavar=("RANK", "BYTES"),
        action="append",
        default=[],
        help=f"cap a specific rank. {rank_requirement}. Repeat for other ranks",
    )


def _output_argument(parser):
    parser.add_argument(
        "-o", "--output", default="-", help="output path (default: stdout)"
    )


def _fabric_output_arguments(parser):
    parser.add_argument(
        "--format",
        choices=("bundle", "topology", "hierarchy", "ranks"),
        default="bundle",
    )
    _output_argument(parser)


def _fabric_replacement_argument(parser):
    parser.add_argument(
        "--replace-device",
        nargs=4,
        action="append",
        default=[],
        metavar=("OLD_HOST", "OLD_DEVICE", "NEW_HOST", "NEW_DEVICE"),
        help="give a departed device's logical rank to a named spare",
    )


def _batch_relocation_arguments(parser):
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--split-batches",
        action="store_true",
        help="split batches into unit instructions and verify the new peer order",
    )
    modes.add_argument(
        "--split-crossings",
        action="store_true",
        help="split only batches that cross relocated peer boundaries",
    )


def _replan_budget_arguments(parser):
    parser.add_argument(
        "--max-extra-transfers", type=int, default=DEFAULT_MAX_EXTRA_TRANSFERS
    )
    parser.add_argument("--max-rounds", type=int)
    parser.add_argument(
        "--exact-suffix",
        action="store_true",
        help="keep the executable prefix and prove a minimum-transfer suffix with ordered reductions",
    )
    prefix = parser.add_mutually_exclusive_group()
    prefix.add_argument(
        "--preserve-rounds",
        type=int,
        help="keep this many executable original rounds with --exact-suffix",
    )
    prefix.add_argument(
        "--fit-prefix",
        action="store_true",
        help="find the longest executable prefix within --max-rounds and the transfer budget",
    )
    parser.add_argument(
        "--timeout-ms", type=int, help="time limit for --exact-suffix (default: 10000)"
    )


def _fused_export_arguments(parser, choices, default):
    parser.add_argument("--format", choices=choices, default=default)
    parser.add_argument("--channels", type=int, help="maximum Simple XML channels")
    parser.add_argument(
        "--max-bytes", type=int, help="exclusive XML message byte limit"
    )
    parser.add_argument(
        "--accumulate-in-output",
        action="store_true",
        help="use the final output for fused accumulators with a single reader",
    )
    parser.add_argument("--max-work-items", type=int, default=DEFAULT_FUSED_WORK_ITEMS)
    _scratch_arguments(parser)
    _output_argument(parser)


def _xml_arguments(parser, *, allow_inplace=False):
    parser.add_argument(
        "--protocol",
        choices=tuple(RuntimeProtocol),
        help="XML protocol (default: Simple)",
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="combine contiguous LL and LL128 copies and transfers",
    )
    if allow_inplace:
        parser.add_argument(
            "--inplace",
            action="store_true",
            help="alias buffers for allgather, reduce-scatter, or allreduce",
        )
    else:
        parser.set_defaults(inplace=False)
    parser.add_argument(
        "--compact",
        action="store_true",
        help="try zero-scratch fusion for one-channel schedules",
    )
    parser.add_argument(
        "--channels", type=int, help="maximum CommScheduler XML channels (default: 1)"
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        help="exclusive CommScheduler XML message size limit (default: 128 MiB)",
    )
    _scratch_arguments(parser)


def _scratch_arguments(parser):
    parser.add_argument(
        "--reuse-scratch",
        action="store_true",
        help="reuse scratch where XML dependencies prove safe lifetimes",
    )
    parser.add_argument(
        "--max-scratch-slots",
        type=int,
        help="upper bound on allocated scratch slots per rank",
    )
    parser.add_argument(
        "--max-scratch-bytes",
        type=int,
        help="per-rank scratch reservation budget at the emitted XML message window",
    )
    parser.add_argument(
        "--exact-scratch",
        action="store_true",
        help="prove minimum scratch allocation with the emitted dependencies",
    )
    parser.add_argument(
        "--scratch-timeout-ms",
        type=int,
        help="shared time budget for --exact-scratch (default: 10000)",
    )


def _plan_arguments(parser):
    parser.add_argument(
        "--topology", required=True, help="path to a v2 topology JSON document"
    )
    parser.add_argument(
        "--routing",
        choices=("cost", "compare", "exact"),
        default="cost",
        help="use link costs, compare heuristic routes, or prove a minimum round count",
    )
    parser.add_argument(
        "--max-rounds", type=int, help="limit the exact search to this round count"
    )
    parser.add_argument(
        "--timeout-ms", type=int, help="exact search time budget (default: 10000 ms)"
    )
    parser.set_defaults(handler=_plan)
    _output_argument(parser)


def _pipeline_search_arguments(parser):
    parser.add_argument("--max-interval", type=int, required=True)
    parser.add_argument("--max-latency", type=int, required=True)
    parser.add_argument("--max-reductions-per-rank", type=int)
    parser.add_argument("--timeout-ms", type=int, default=DEFAULT_EXACT_TIMEOUT_MS)
    parser.add_argument(
        "--max-work-items", type=int, default=DEFAULT_WORKLOAD_WORK_ITEMS
    )
    _output_argument(parser)


def _input_write_argument(parser):
    parser.add_argument(
        "--allow-input-writes",
        action="store_true",
        help="accept checked input accumulation in ReduceScatter or custom XML",
    )


def _runtime_query_arguments(parser, *, allow_custom=True):
    parser.add_argument(
        "collective",
        help="collective name or custom" if allow_custom else "stock collective name",
    )
    parser.add_argument("--ranks", type=int, required=True)
    parser.add_argument("--count", type=int, required=True, help="call element count")
    parser.add_argument("--element-bytes", type=int, help="call scalar width in bytes")
    parser.add_argument(
        "--dtype",
        choices=tuple(DType),
        help="infer scalar width and check catalog datatype eligibility",
    )
    parser.add_argument("--inplace", action="store_true")
    _input_write_argument(parser)
    parser.add_argument(
        "--protocol",
        choices=tuple(RuntimeProtocol),
        help="require the selected XML protocol",
    )
    if allow_custom:
        parser.add_argument("--spec", help="v2 custom collective specification")
    else:
        parser.set_defaults(spec=None)
    parser.add_argument("--topology", help="check required directed links")


def _collective_layout_arguments(parser):
    collective = parser.add_mutually_exclusive_group(required=True)
    collective.add_argument("--collective", choices=_PLAN_NAMES)
    collective.add_argument("--spec", help="v2 custom collective specification")
    parser.add_argument("--chunks", type=int, help="chunks per collective lane")
    parser.add_argument("--root", type=int, help="rank for a single-root collective")
    parser.add_argument("--roots", type=int, nargs="+", help="ordered multiroot lanes")


def _analysis_arguments(parser):
    _collective_layout_arguments(parser)
    parser.add_argument("--topology", required=True, help="v2 topology JSON document")


def _variant_arguments(parser, document="topology"):
    parser.add_argument(
        "--variant",
        nargs=2,
        action="append",
        required=True,
        metavar=("NAME", document.upper()),
        help=f"named {document} with the common rank order (repeat for each variant)",
    )
    _output_argument(parser)


def _cost_input_arguments(parser, *, variant_profiles=False):
    parser.add_argument("--element-bytes", type=int, required=True)
    if variant_profiles:
        _variant_arguments(parser, "profile")
    else:
        parser.add_argument(
            "--profile", required=True, help="topology-bound performance profile JSON"
        )
        _output_argument(parser)
    parser.add_argument("--max-work-items", type=int, default=DEFAULT_COST_WORK_ITEMS)


def _cost_arguments(parser, *, variant_profiles=False):
    volume = parser.add_mutually_exclusive_group(required=True)
    volume.add_argument(
        "--count", type=int, help="collective call count for built-in requests"
    )
    volume.add_argument(
        "--elements-per-chunk", type=int, help="scalar count per custom chunk"
    )
    _cost_input_arguments(parser, variant_profiles=variant_profiles)


def _cost_search_arguments(parser):
    request = parser.add_mutually_exclusive_group(required=True)
    request.add_argument("--collective", choices=_PLAN_NAMES)
    request.add_argument("--spec", help="v2 custom collective specification")
    parser.add_argument(
        "--chunks",
        type=int,
        nargs="+",
        help="finite chunk counts to search (default: 1)",
    )
    parser.add_argument("--root", type=int, help="rank for a single-root collective")
    parser.add_argument("--roots", type=int, nargs="+", help="ordered multiroot lanes")
    parser.add_argument("--max-rounds", type=int, required=True)
    parser.add_argument("--timeout-ms", type=int, required=True)


def _parser():
    parser = argparse.ArgumentParser(
        prog="commscheduler", description="Compile and verify collective schedules offline"
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    subcommands = parser.add_subparsers(required=True)

    topology = subcommands.add_parser("topology", help="write a topology preset")
    topology.add_argument("shape", choices=("ring", "line", "complete"))
    topology.add_argument("--ranks", type=int, required=True)
    topology.add_argument(
        "--capacity", type=int, default=1, help="chunks allowed per link per round"
    )
    topology.set_defaults(handler=_topology)
    _output_argument(topology)

    inspected_topology = subcommands.add_parser(
        "inspect-topology", help="summarize ranks, links and capacity groups"
    )
    inspected_topology.add_argument("topology")
    _output_argument(inspected_topology)
    inspected_topology.set_defaults(handler=_inspect_topology)

    imported = subcommands.add_parser(
        "import-topology", help="read a saved NVIDIA GPU topology matrix"
    )
    imported.add_argument("capture", help="path to an nvidia-smi topo -m capture")
    imported.add_argument(
        "--devices", nargs="+", help="visible GPU labels in communicator rank order"
    )
    imported.add_argument(
        "--gpu-inventory", help="saved NVIDIA GPU index, UUID, and PCI bus address CSV"
    )
    imported.add_argument(
        "--peer-access",
        action="append",
        default=[],
        metavar="CAPTURE",
        help="require peer access in a saved nvidia-smi topo -p2p report (repeatable)",
    )
    imported.add_argument(
        "--format",
        choices=("topology", "ranks", "hierarchy"),
        default="topology",
        help="write the link graph, rank affinities, or memory NUMA groups",
    )
    imported.add_argument(
        "--leader",
        action="append",
        default=[],
        metavar="GPU",
        help="choose a GPU as its memory NUMA group leader (repeat by group)",
    )
    imported.set_defaults(handler=_import_topology)
    _output_argument(imported)

    composed_fabric = subcommands.add_parser(
        "compose-fabric", help="resolve a multi-host fabric layout"
    )
    composed_fabric.add_argument(
        "layout", help="path to a named fabric layout or - for stdin"
    )
    composed_fabric.set_defaults(handler=_compose_fabric)
    _fabric_output_arguments(composed_fabric)

    replicated_fabric = subcommands.add_parser(
        "replicate-fabric",
        help="replicate a local topology across hosts with shared fabric ports",
    )
    replicated_fabric.add_argument("topology", help="local v2 topology or - for stdin")
    replicated_fabric.add_argument(
        "--hosts", nargs="+", required=True, help="host names in global rank order"
    )
    replicated_fabric.add_argument(
        "--devices", nargs="+", help="device labels in local rank order"
    )
    replicated_fabric.add_argument(
        "--leader", type=int, default=0, help="local leader rank per host"
    )
    replicated_fabric.add_argument(
        "--remote-capacity",
        type=int,
        default=1,
        help="chunks per round on each cross-host link",
    )
    replicated_fabric.add_argument(
        "--remote-cost", type=int, default=1, help="routing cost of a cross-host link"
    )
    replicated_fabric.add_argument(
        "--ingress-capacity", type=int, help="shared incoming chunks per host per round"
    )
    replicated_fabric.add_argument(
        "--egress-capacity", type=int, help="shared outgoing chunks per host per round"
    )
    replicated_fabric.add_argument(
        "--max-work-items", type=int, default=DEFAULT_FABRIC_REPLICATION_WORK_ITEMS
    )
    replicated_fabric.set_defaults(handler=_replicate_fabric)
    _fabric_output_arguments(replicated_fabric)

    selected_fabric = subcommands.add_parser(
        "select-fabric", help="extract an ordered communicator from a resolved fabric"
    )
    selected_fabric.add_argument("fabric", help="resolved bundle or - for stdin")
    selected_fabric.add_argument(
        "--device",
        action="append",
        nargs=2,
        required=True,
        metavar=("HOST", "GPU"),
        help="select a device in rank order (repeat for each rank)",
    )
    selected_fabric.add_argument(
        "--leader",
        action="append",
        default=[],
        nargs=2,
        metavar=("HOST", "GPU"),
        help="use a selected device as that host's leader",
    )
    selected_fabric.set_defaults(handler=_select_fabric)
    _fabric_output_arguments(selected_fabric)

    binding = subcommands.add_parser(
        "bind-fabric-profile", help="bind named fabric link rates to global ranks"
    )
    binding.add_argument(
        "fabric", help="resolved bundle from compose-fabric or replicate-fabric"
    )
    binding.add_argument("profile", help="named fabric timing profile or - for stdin")
    binding.add_argument(
        "--from-fabric",
        help="source bundle describing every device in the full profile",
    )
    binding.add_argument(
        "--allow-removed-links",
        action="store_true",
        help="project rates when the target removes some source links",
    )
    binding.set_defaults(handler=_bind_fabric_profile)
    _output_argument(binding)

    migration = subcommands.add_parser(
        "migrate-fabric-plan", help="move a plan between verified device rank maps"
    )
    migration.add_argument("schedule", help="portable plan in source rank order")
    migration.add_argument("source", help="original composed fabric bundle")
    migration.add_argument("target", help="destination composed fabric bundle")
    migration.add_argument(
        "--format", choices=("schedule", "mapping", "inputs"), default="schedule"
    )
    migration.add_argument(
        "--inputs", help="per-rank JSON scalar arrays in source order"
    )
    migration.add_argument(
        "--elements-per-chunk", type=int, help="scalar width of each input chunk"
    )
    _fabric_replacement_argument(migration)
    migration.set_defaults(handler=_migrate_fabric_plan)
    _output_argument(migration)

    repaired_fabric = subcommands.add_parser(
        "repair-fabric-plan", help="repair a plan after changes to a named fabric"
    )
    repaired_fabric.add_argument("schedule", help="portable plan in source rank order")
    repaired_fabric.add_argument("source", help="original composed fabric bundle")
    repaired_fabric.add_argument("target", help="updated composed fabric bundle")
    repaired_fabric.add_argument(
        "--format", choices=("schedule", "details", "inputs"), default="schedule"
    )
    repaired_fabric.add_argument(
        "--inputs", help="per-rank JSON scalar arrays in source order"
    )
    repaired_fabric.add_argument(
        "--elements-per-chunk", type=int, help="scalar width of each input chunk"
    )
    _fabric_replacement_argument(repaired_fabric)
    _replan_budget_arguments(repaired_fabric)
    repaired_fabric.set_defaults(handler=_repair_fabric_plan)
    _output_argument(repaired_fabric)

    intersection = subcommands.add_parser(
        "intersect-topologies",
        help="derive common link and shared capacity constraints",
    )
    _variant_arguments(intersection)
    intersection.set_defaults(handler=_intersect_variants)

    inspect_variants = subcommands.add_parser(
        "inspect-variants", help="report which fabric determines each common constraint"
    )
    _variant_arguments(inspect_variants)
    inspect_variants.set_defaults(handler=_inspect_variants)

    plan_variants = subcommands.add_parser(
        "plan-variants", help="compile one schedule across named topology variants"
    )
    _variant_arguments(plan_variants)
    _collective_layout_arguments(plan_variants)
    plan_variants.add_argument(
        "--routing", choices=("cost", "compare", "exact"), default="cost"
    )
    plan_variants.add_argument(
        "--max-rounds", type=int, help="bound exact scheduling rounds"
    )
    plan_variants.add_argument(
        "--timeout-ms", type=int, help="exact solver time budget"
    )
    plan_variants.set_defaults(handler=_plan_variants)

    check_variants = subcommands.add_parser(
        "check-variants", help="validate a fixed plan against each supplied topology"
    )
    check_variants.add_argument(
        "schedule", help="existing portable Plan or - for stdin"
    )
    _variant_arguments(check_variants)
    check_variants.set_defaults(handler=_check_variants)

    variant_bounds = subcommands.add_parser(
        "bounds-variants", help="certify round bounds for common and individual fabrics"
    )
    _variant_arguments(variant_bounds)
    _collective_layout_arguments(variant_bounds)
    variant_bounds.add_argument(
        "--max-work-items", type=int, default=DEFAULT_BOUND_WORK_ITEMS
    )
    variant_bounds.set_defaults(handler=_bounds_variants)

    matching = subcommands.add_parser(
        "match-topology", help="find a verified rank bijection"
    )
    matching.add_argument("source")
    matching.add_argument("target")
    matching.set_defaults(handler=_match_topology)
    transplant = subcommands.add_parser(
        "transplant", help="relabel a plan for an equivalent topology"
    )
    transplant.add_argument("schedule")
    transplant.add_argument("target")
    transplant.add_argument("--mapping", type=int, nargs="+", metavar="RANK")
    transplant.set_defaults(handler=_transplant_topology)
    for command in (matching, transplant):
        command.add_argument(
            "--max-states", type=int, default=DEFAULT_ISOMORPHISM_STATES
        )
        _output_argument(command)

    replan = subcommands.add_parser(
        "replan", help="repair a plan for changed links and capacity limits"
    )
    replan.add_argument("schedule")
    replan.add_argument("topology")
    replan.add_argument("--allow-relabel", action="store_true")
    replan.add_argument("--max-states", type=int, default=DEFAULT_ISOMORPHISM_STATES)
    _replan_budget_arguments(replan)
    replan.add_argument(
        "--details",
        action="store_true",
        help="include the repaired plan and diagnostics",
    )
    replan.set_defaults(handler=_replan_topology)
    _output_argument(replan)

    plan = subcommands.add_parser(
        "plan", help="compile a collective against a topology"
    )
    plan.add_argument("collective", choices=_PLAN_NAMES)
    plan.add_argument("--chunks", type=int, default=1)
    plan.add_argument("--root", type=int, help="rank for a single-root collective")
    plan.add_argument(
        "--roots",
        type=int,
        nargs="+",
        help="ordered lane roots for a multiroot collective",
    )
    plan.set_defaults(spec=None)
    _plan_arguments(plan)

    custom = subcommands.add_parser(
        "plan-custom",
        help="compile outputs defined by an input provenance specification",
    )
    custom.add_argument("spec", help="path to a v2 custom collective JSON document")
    _plan_arguments(custom)

    fused = subcommands.add_parser(
        "plan-fused", help="prove a minimum-step receive-and-reduce trace"
    )
    fused.add_argument(
        "collective",
        choices=(Collective.ALLREDUCE.value, Collective.REDUCE_SCATTER.value),
    )
    fused.add_argument("--topology", required=True, help="v2 topology JSON document")
    fused.add_argument("--hierarchy", help="v2 host partition JSON document")
    fused.add_argument(
        "--max-fabric-transfers", type=int, help="cap on chunk transfers between hosts"
    )
    fused.add_argument("--chunks", type=int, default=1)
    fused.add_argument("--max-steps", type=int, required=True)
    fused.add_argument(
        "--max-wire-rounds",
        type=int,
        help="total transfer rounds, with several wire rounds allowed per dependency step",
    )
    fused.add_argument("--timeout-ms", type=int, default=DEFAULT_EXACT_TIMEOUT_MS)
    _fused_export_arguments(fused, ("trace", "schedule", "commscheduler-xml"), "trace")
    fused.set_defaults(handler=_plan_fused)

    check_fused = subcommands.add_parser(
        "check-fused", help="verify fused trace provenance and capacity"
    )
    check_fused.add_argument("trace")
    check_fused.add_argument(
        "--max-work-items", type=int, default=DEFAULT_FUSED_WORK_ITEMS
    )
    check_fused.set_defaults(handler=_check_fused)
    _output_argument(check_fused)

    export_fused = subcommands.add_parser(
        "export-fused", help="lower a validated fused reduction trace"
    )
    export_fused.add_argument("trace")
    _fused_export_arguments(export_fused, ("schedule", "commscheduler-xml"), "commscheduler-xml")
    export_fused.set_defaults(handler=_export_fused)

    workload = subcommands.add_parser(
        "plan-workload", help="prove minimum rounds for independent collective jobs"
    )
    workload.add_argument("workload", help="v2 collective workload JSON document")
    workload.add_argument(
        "--routing",
        choices=("fixed", "joint"),
        default="fixed",
        help="place fixed routes or synthesize routes jointly around reservations",
    )
    workload.add_argument("--max-rounds", type=int, required=True)
    workload.add_argument("--timeout-ms", type=int, default=DEFAULT_EXACT_TIMEOUT_MS)
    workload.add_argument("--max-reductions-per-rank", type=int)
    workload.add_argument(
        "--max-work-items", type=int, default=DEFAULT_WORKLOAD_WORK_ITEMS
    )
    workload.add_argument(
        "--format", choices=("witness", "schedule"), default="witness"
    )
    workload.set_defaults(handler=_plan_workload)
    _output_argument(workload)

    check_workload = subcommands.add_parser(
        "check-workload", help="verify workload placement windows and provenance"
    )
    check_workload.add_argument("witness")
    check_workload.add_argument(
        "--reprove-timeout-ms",
        type=int,
        help="run a fresh complete search for the minimum",
    )
    check_workload.add_argument(
        "--max-work-items", type=int, default=DEFAULT_WORKLOAD_WORK_ITEMS
    )
    check_workload.add_argument(
        "--format", choices=("report", "schedule"), default="report"
    )
    check_workload.set_defaults(handler=_check_workload)
    _output_argument(check_workload)

    hierarchical = subcommands.add_parser(
        "plan-hierarchical", help="compile a collective across rank groups"
    )
    hierarchical.add_argument(
        "collective",
        choices=(
            Collective.ALLREDUCE.value,
            Collective.REDUCE_SCATTER.value,
            Collective.ALLTOALL.value,
        ),
    )
    hierarchical.add_argument(
        "--topology", required=True, help="path to a v2 topology JSON document"
    )
    hierarchical.add_argument(
        "--hierarchy", required=True, help="path to a v2 rank-group JSON document"
    )
    hierarchical.add_argument("--chunks", type=int, default=1)
    hierarchical.add_argument(
        "--fallback",
        choices=("global", "error"),
        default="global",
        help="how alltoall handles rank pairs without a route through their groups",
    )
    hierarchical.add_argument("--routing", choices=("cost", "exact"), default="cost")
    hierarchical.add_argument(
        "--max-rounds", type=int, help="required horizon for exact hierarchy"
    )
    hierarchical.add_argument(
        "--max-fabric-transfers", type=int, help="cap on cross-host chunk transmissions"
    )
    hierarchical.add_argument("--timeout-ms", type=int)
    hierarchical.add_argument("--max-work-items", type=int)
    hierarchical.add_argument(
        "--format", choices=("schedule", "report"), default="schedule"
    )
    hierarchical.set_defaults(handler=_plan_hierarchical)
    _output_argument(hierarchical)

    check_hierarchical = subcommands.add_parser(
        "check-hierarchical",
        help="verify host provenance for a hierarchical reduction plan",
    )
    check_hierarchical.add_argument("schedule")
    check_hierarchical.add_argument("--hierarchy", required=True)
    check_hierarchical.set_defaults(handler=_check_hierarchical)
    _output_argument(check_hierarchical)

    distributed = subcommands.add_parser(
        "plan-distributed-alltoall", help="stitch local AllToAll across directed hosts"
    )
    distributed_input = distributed.add_mutually_exclusive_group(required=True)
    distributed_input.add_argument("--topology", help="v2 topology JSON document")
    distributed_input.add_argument(
        "--fabric", help="resolved fabric bundle or - for stdin"
    )
    distributed.add_argument(
        "--hierarchy", help="v2 host partition JSON document (required with --topology)"
    )
    distributed.add_argument("--chunks", type=int, default=1)
    distributed.add_argument(
        "--local-template", help="local AllToAll schedule to reuse on each host"
    )
    distributed.add_argument(
        "--mode", choices=("pipelined", "staged", "exact"), default="pipelined"
    )
    distributed.add_argument(
        "--max-rounds",
        type=int,
        help="required horizon limit for exact distributed placement",
    )
    distributed.add_argument(
        "--timeout-ms",
        type=int,
        help="exact distributed search time budget (default: 10000 ms)",
    )
    distributed.add_argument(
        "--allow-relay",
        action="store_true",
        help="permit intermediate hosts when a direct host route is missing",
    )
    distributed.add_argument(
        "--format", choices=("schedule", "witness"), default="schedule"
    )
    distributed.set_defaults(handler=_plan_distributed)
    distributed_check = subcommands.add_parser(
        "check-distributed", help="validate a distributed AllToAll witness"
    )
    distributed_check.add_argument("witness")
    distributed_check.add_argument(
        "--format",
        choices=("stats", "schedule"),
        default="stats",
        help="report validation results or write the verified plan",
    )
    distributed_check.set_defaults(handler=_check_distributed)
    for command in (distributed, distributed_check):
        command.add_argument(
            "--max-work-items", type=int, default=DEFAULT_DISTRIBUTED_WORK_ITEMS
        )
        _output_argument(command)

    bounds = subcommands.add_parser(
        "bounds", help="certify topology and cut lower bounds"
    )
    _analysis_arguments(bounds)
    bounds.add_argument("--max-work-items", type=int, default=DEFAULT_BOUND_WORK_ITEMS)
    bounds.set_defaults(handler=_bounds)
    _output_argument(bounds)

    frontier = subcommands.add_parser(
        "frontier", help="prove round and transfer tradeoffs"
    )
    _analysis_arguments(frontier)
    frontier.add_argument("--max-rounds", type=int, required=True)
    frontier.add_argument("--timeout-ms", type=int, required=True)
    frontier.set_defaults(handler=_frontier)

    estimate = subcommands.add_parser(
        "estimate-cost", help="estimate schedule duration for a message size"
    )
    estimate.add_argument("schedule")
    _cost_arguments(estimate)
    estimate.set_defaults(handler=_estimate_cost)

    performance = subcommands.add_parser(
        "select-plan", help="select a verified plan by estimated message duration"
    )
    performance.add_argument("schedules", nargs="+")
    performance.add_argument(
        "--format", choices=("report", "schedule"), default="report"
    )
    _cost_arguments(performance)
    performance.set_defaults(handler=_select_plan)

    variant_estimate = subcommands.add_parser(
        "estimate-variant-cost", help="price a fixed schedule on each named fabric"
    )
    variant_estimate.add_argument("schedule")
    _cost_arguments(variant_estimate, variant_profiles=True)
    variant_estimate.set_defaults(handler=_estimate_variant_cost)

    variant_selection = subcommands.add_parser(
        "select-variant-plan",
        help="select the smallest worst-fabric duration from saved plans",
    )
    variant_selection.add_argument("schedules", nargs="+")
    variant_selection.add_argument(
        "--format", choices=("report", "schedule"), default="report"
    )
    _cost_arguments(variant_selection, variant_profiles=True)
    variant_selection.set_defaults(handler=_select_variant_plan)

    variant_routes = subcommands.add_parser(
        "propose-variant-plans",
        help="generate and price routes guided by named fabric profiles",
    )
    _collective_layout_arguments(variant_routes)
    variant_routes.add_argument(
        "--format", choices=("report", "schedule"), default="report"
    )
    _cost_arguments(variant_routes, variant_profiles=True)
    variant_routes.set_defaults(handler=_propose_variant_plans)

    variant_portfolio = subcommands.add_parser(
        "select-variant-portfolio",
        help="select a bounded set of plans for known active fabrics",
    )
    variant_portfolio.add_argument(
        "--candidate",
        action="append",
        nargs=2,
        required=True,
        metavar=("NAME", "SCHEDULE"),
        help="candidate schedule (repeat for each plan)",
    )
    variant_portfolio.add_argument("--max-plans", type=int, required=True)
    variant_portfolio.add_argument(
        "--format", choices=("report", "deployment"), default="report"
    )
    _cost_arguments(variant_portfolio, variant_profiles=True)
    variant_portfolio.set_defaults(handler=_select_variant_portfolio)

    solve_cost = subcommands.add_parser(
        "solve-cost", help="synthesize a minimum-duration plan for a message size"
    )
    _cost_search_arguments(solve_cost)
    solve_cost.add_argument(
        "--format", choices=("report", "schedule"), default="report"
    )
    _cost_arguments(solve_cost)
    solve_cost.set_defaults(handler=_solve_cost)

    variant_solve = subcommands.add_parser(
        "solve-variant-cost",
        help="prove a bounded minimum worst-fabric schedule duration",
    )
    _cost_search_arguments(variant_solve)
    variant_solve.add_argument(
        "--format", choices=("report", "schedule"), default="report"
    )
    variant_solve.add_argument(
        "--initial-plan", help="verified incumbent schedule for a single chunk layout"
    )
    _cost_arguments(variant_solve, variant_profiles=True)
    variant_solve.set_defaults(handler=_solve_variant_cost)

    portfolio = subcommands.add_parser(
        "solve-portfolio", help="synthesize plans for a finite set of message sizes"
    )
    _cost_search_arguments(portfolio)
    _cost_input_arguments(portfolio)
    portfolio.add_argument("--message-bytes", type=int, nargs="+", required=True)
    portfolio.set_defaults(handler=_solve_portfolio)

    check_portfolio = subcommands.add_parser(
        "check-portfolio",
        help="validate saved portfolio plans and optionally reprove minima",
    )
    check_portfolio.add_argument("portfolio")
    check_portfolio.add_argument("--reprove-timeout-ms", type=int)
    check_portfolio.add_argument(
        "--max-work-items", type=int, default=DEFAULT_COST_WORK_ITEMS
    )
    check_portfolio.set_defaults(handler=_check_portfolio)
    _output_argument(check_portfolio)

    select_portfolio = subcommands.add_parser(
        "select-portfolio", help="select a proven plan for a configured byte size"
    )
    select_portfolio.add_argument("portfolio")
    select_portfolio.add_argument("--message-bytes", type=int, required=True)
    select_portfolio.add_argument(
        "--max-work-items", type=int, default=DEFAULT_COST_WORK_ITEMS
    )
    select_portfolio.set_defaults(handler=_select_portfolio)
    _output_argument(select_portfolio)

    portfolio_catalog = subcommands.add_parser(
        "export-portfolio-catalog", help="write a verified exact-size runtime catalog"
    )
    portfolio_catalog.add_argument("portfolio")
    portfolio_catalog.add_argument(
        "directory", help="new directory for the manifest and XML assets"
    )
    portfolio_catalog.add_argument("--channels", type=int, default=1)
    portfolio_catalog.add_argument(
        "--dtype",
        choices=tuple(DType),
        action="append",
        help="restrict catalog entries to a datatype. Repeat to allow more",
    )
    portfolio_catalog.add_argument(
        "--max-work-items", type=int, default=DEFAULT_COST_WORK_ITEMS
    )
    _scratch_arguments(portfolio_catalog)
    portfolio_catalog.set_defaults(handler=_export_portfolio_catalog)

    authored = subcommands.add_parser(
        "compile", help="compile an explicitly authored schedule program"
    )
    authored.add_argument("program", help="path to a v2 program JSON document")
    authored.add_argument(
        "--topology", required=True, help="path to a v2 topology JSON document"
    )
    authored.add_argument(
        "--format", choices=("schedule", "commscheduler-xml"), default="schedule"
    )
    authored.add_argument(
        "--scheduling",
        choices=("greedy", "exact"),
        default="greedy",
        help="place operations greedily or prove a minimum round count",
    )
    authored.add_argument(
        "--max-rounds", type=int, help="maximum round count for exact scheduling"
    )
    authored.add_argument(
        "--timeout-ms", type=int, help="time budget for exact scheduling"
    )
    _xml_arguments(authored, allow_inplace=True)
    authored.set_defaults(handler=_compile)
    _output_argument(authored)

    check = subcommands.add_parser(
        "check", help="validate a schedule and report its resource usage"
    )
    check.add_argument("schedule")
    check.add_argument(
        "--capacity-report",
        action="store_true",
        help="include per-link and shared-group totals, peaks and saturated rounds",
    )
    check.set_defaults(handler=_check)
    _output_argument(check)

    comparison = subcommands.add_parser(
        "compare-plans",
        help="compare two schedules by topology, request, outputs and rounds",
    )
    comparison.add_argument("baseline")
    comparison.add_argument("candidate")
    comparison.set_defaults(handler=_compare_plans)
    _output_argument(comparison)

    replay = subcommands.add_parser(
        "replay",
        help="run the CPU reference and optionally check runtime values and origins",
    )
    replay.add_argument("schedule")
    replay_inputs = replay.add_mutually_exclusive_group(required=True)
    replay_inputs.add_argument(
        "--inputs", help="per-rank input arrays in flat scalar order"
    )
    replay_inputs.add_argument(
        "--binary-inputs", help="manifest of checked per-rank binary buffers"
    )
    artifacts = replay.add_mutually_exclusive_group()
    artifacts.add_argument("--xml", help="compare with a runtime XML program")
    artifacts.add_argument("--padded", help="compare with an export-padded bundle")
    replay.add_argument(
        "--elements-per-chunk",
        type=int,
        help="scalar values per chunk, inferred from binary input metadata",
    )
    replay.add_argument(
        "--dtype",
        choices=tuple(DType),
        help="fixed-width CPU arithmetic for both executions",
    )
    replay.add_argument(
        "--element-bytes",
        type=int,
        help="runtime width, inferred from the datatype when supplied",
    )
    replay.add_argument("--allow-input-writes", action="store_true")
    replay.add_argument(
        "--binary-output", help="new directory for typed result buffers"
    )
    replay.add_argument(
        "--output-byte-order",
        choices=("little", "big"),
        help="byte order for binary results",
    )
    replay.add_argument(
        "--max-work-items", type=int, default=DEFAULT_MESSAGE_WORK_ITEMS
    )
    replay.set_defaults(handler=_replay)
    _output_argument(replay)

    expansion = subcommands.add_parser(
        "expand", help="schedule independent instances across the message chunks"
    )
    expansion.add_argument("schedule")
    expansion.add_argument("--instances", type=int, required=True)
    expansion.add_argument(
        "--layout", choices=("blocked", "interleaved"), default="blocked"
    )
    expansion.add_argument("--max-work-items", type=int, default=DEFAULT_MAX_WORK_ITEMS)
    expansion.set_defaults(handler=_expand)
    _output_argument(expansion)

    pipeline = subcommands.add_parser(
        "plan-pipeline",
        help="prove a repeating launch interval for a fixed collective route",
    )
    pipeline.add_argument("schedule", help="source collective Plan")
    pipeline.add_argument("--preserve-rounds", action="store_true")
    _pipeline_search_arguments(pipeline)
    pipeline.set_defaults(handler=_plan_pipeline)

    joint_pipeline = subcommands.add_parser(
        "solve-pipeline", help="synthesize collective routes for periodic launches"
    )
    _analysis_arguments(joint_pipeline)
    _pipeline_search_arguments(joint_pipeline)
    joint_pipeline.set_defaults(handler=_solve_pipeline)

    checked_pipeline = subcommands.add_parser(
        "check-pipeline", help="replay one launch and verify steady-state capacity"
    )
    checked_pipeline.add_argument("pipeline")
    checked_pipeline.add_argument("--reprove-timeout-ms", type=int)
    checked_pipeline.add_argument(
        "--max-work-items", type=int, default=DEFAULT_WORKLOAD_WORK_ITEMS
    )
    checked_pipeline.set_defaults(handler=_check_pipeline)
    _output_argument(checked_pipeline)

    expanded_pipeline = subcommands.add_parser(
        "expand-pipeline", help="materialize a finite number of periodic launches"
    )
    expanded_pipeline.add_argument("pipeline")
    expanded_pipeline.add_argument("--instances", type=int, required=True)
    expanded_pipeline.add_argument(
        "--format", choices=("schedule", "witness"), default="schedule"
    )
    expanded_pipeline.add_argument(
        "--max-work-items", type=int, default=DEFAULT_WORKLOAD_WORK_ITEMS
    )
    expanded_pipeline.set_defaults(handler=_expand_pipeline)
    _output_argument(expanded_pipeline)

    composition = subcommands.add_parser(
        "compose", help="pipeline verified collective schedules"
    )
    composition.add_argument("schedules", nargs="+")
    composition.add_argument(
        "--spec", help="explicit v2 custom collective result contract"
    )
    composition.add_argument(
        "--max-work-items", type=int, default=DEFAULT_COMPOSITION_WORK_ITEMS
    )
    composition.set_defaults(handler=_compose)
    _output_argument(composition)

    broadcast = subcommands.add_parser(
        "lower-broadcast",
        help="express a fixed-root broadcast as an explicit custom plan",
    )
    broadcast.add_argument("schedule", help="built-in broadcast plan or - for stdin")
    broadcast.set_defaults(handler=_lower_broadcast)
    _output_argument(broadcast)

    custom_launch = subcommands.add_parser(
        "check-custom-launch",
        help="check a custom runtime call and report rank buffer sizes",
    )
    custom_launch.add_argument("schedule", help="portable custom plan or - for stdin")
    custom_launch.add_argument(
        "--xml", required=True, help="custom runtime XML program"
    )
    custom_launch.add_argument(
        "--count", required=True, type=int, help="total message elements"
    )
    custom_launch.add_argument("--dtype", required=True, choices=tuple(DType))
    _input_write_argument(custom_launch)
    custom_launch.set_defaults(handler=_check_custom_launch)
    _output_argument(custom_launch)

    stock_launch = subcommands.add_parser(
        "check-stock-launch",
        help="check the native call and per-rank storage for stock XML",
    )
    _runtime_query_arguments(stock_launch, allow_custom=False)
    stock_source = stock_launch.add_mutually_exclusive_group(required=True)
    stock_source.add_argument("--xml", help="CommScheduler runtime XML file or - for stdin")
    stock_source.add_argument("--catalog", type=Path, help="local runtime catalog JSON")
    stock_launch.set_defaults(handler=_check_stock_launch)
    _output_argument(stock_launch)

    check_xml = subcommands.add_parser("check-xml", help="verify an CommScheduler XML program")
    replay_xml = subcommands.add_parser(
        "replay-xml",
        help="replay one CommScheduler XML iteration on a CPU",
    )
    for command in (check_xml, replay_xml):
        command.add_argument("xml", help="CommScheduler runtime XML file or - for stdin")
        command.add_argument("--spec", help="v2 custom collective specification")
        _input_write_argument(command)
        command.set_defaults(handler=_runtime, inputs=None)
        _output_argument(command)
    replay_xml.add_argument(
        "--inputs", required=True, help="JSON array of per-rank numeric inputs"
    )

    relabel_xml = subcommands.add_parser(
        "relabel-xml", help="move validated runtime XML to another rank order"
    )
    relabel_xml.add_argument("xml", help="CommScheduler runtime XML file or - for stdin")
    xml_mapping = relabel_xml.add_mutually_exclusive_group(required=True)
    xml_mapping.add_argument(
        "--mapping",
        type=int,
        nargs="+",
        help="target rank for each source rank",
    )
    xml_mapping.add_argument(
        "--fabric",
        nargs=2,
        metavar=("SOURCE", "TARGET"),
        help="map devices between equivalent fabric bundles",
    )
    relabel_xml.add_argument("--spec", help="v2 custom collective specification")
    _batch_relocation_arguments(relabel_xml)
    relabel_xml.add_argument(
        "--format",
        choices=("xml", "bundle"),
        default="xml",
        help="include the remapped spec in a JSON bundle",
    )
    _fabric_replacement_argument(relabel_xml)
    _input_write_argument(relabel_xml)
    relabel_xml.set_defaults(handler=_relabel_xml)
    _output_argument(relabel_xml)

    for name, analyze, description in (
        (
            "catalog-memory",
            scratch_document,
            "check scratch registration across verified XML programs",
        ),
        (
            "catalog-capacity",
            capacity_document,
            "calculate tighter XML bounds preserving every eligible call",
        ),
    ):
        memory = subcommands.add_parser(name, help=description)
        _catalog_budget_arguments(memory, "Requires --ranks")
        memory.add_argument(
            "--ranks", type=int, help="inspect only this communicator size"
        )
        memory.set_defaults(handler=_catalog_memory, analyze=analyze)

    compact = subcommands.add_parser(
        "compact-catalog",
        help="export a verified catalog with tighter registration bounds",
    )
    _catalog_budget_arguments(compact, "Requires a single communicator size")
    compact.add_argument("directory", type=Path, help="new output directory")
    compact.set_defaults(handler=_compact_catalog)

    relocate = subcommands.add_parser(
        "relocate-catalog", help="move a verified catalog between equivalent fabrics"
    )
    relocate.add_argument("catalog", type=Path, help="local runtime catalog JSON")
    relocate.add_argument("source", help="source fabric bundle or - for stdin")
    relocate.add_argument("target", help="target fabric bundle or - for stdin")
    relocate.add_argument("directory", type=Path, help="new output directory")
    _batch_relocation_arguments(relocate)
    _fabric_replacement_argument(relocate)
    relocate.set_defaults(handler=_relocate_catalog)

    native_config = subcommands.add_parser(
        "export-native-config", help="publish a verified stock catalog for CommScheduler_CONFIG"
    )
    native_config.add_argument(
        "catalog", type=Path, help="local stock runtime catalog JSON"
    )
    native_config.add_argument(
        "directory", type=Path, help="new directory accessible from the communicator"
    )
    native_config.set_defaults(handler=_export_native_config)

    verify_config = subcommands.add_parser(
        "verify-native-config",
        help="check the published native descriptor and assets against a catalog",
    )
    verify_config.add_argument(
        "catalog", type=Path, help="original verified stock catalog JSON"
    )
    verify_config.add_argument("config", type=Path, help="published CommScheduler_CONFIG XML")
    verify_config.set_defaults(handler=_verify_native_config)

    selection = subcommands.add_parser(
        "select-runtime", help="explain which verified catalog program matches a call"
    )
    selection.add_argument("catalog", type=Path, help="local runtime catalog JSON")
    _runtime_query_arguments(selection)
    selection.set_defaults(handler=_select_runtime)

    message = subcommands.add_parser(
        "replay-message",
        help="replay aligned per-rank scalar buffers in an CommScheduler program",
    )
    _runtime_query_arguments(message)
    source = message.add_mutually_exclusive_group(required=True)
    source.add_argument("--catalog", type=Path, help="local runtime catalog JSON")
    source.add_argument("--xml", help="CommScheduler runtime XML file or - for stdin")
    message.add_argument(
        "--inputs", required=True, help="JSON array of per-rank scalar buffers"
    )
    message.add_argument(
        "--max-work-items", type=int, default=DEFAULT_MESSAGE_WORK_ITEMS
    )
    message.set_defaults(handler=_replay_message)

    traffic = subcommands.add_parser(
        "runtime-traffic",
        help="report LL and LL128 payload and proxy steps by directed peer",
    )
    _runtime_query_arguments(traffic)
    traffic_source = traffic.add_mutually_exclusive_group(required=True)
    traffic_source.add_argument(
        "--catalog", type=Path, help="local runtime catalog JSON"
    )
    traffic_source.add_argument("--xml", help="CommScheduler runtime XML file or - for stdin")
    traffic.set_defaults(handler=_runtime_traffic)
    _output_argument(traffic)

    export = subcommands.add_parser(
        "export", help="render a verified schedule as CSV, DOT, or CommScheduler XML"
    )
    export.add_argument("schedule")
    export.add_argument("--format", required=True, choices=("csv", "dot", "commscheduler-xml"))
    _xml_arguments(export, allow_inplace=True)
    export.set_defaults(handler=_export)
    _output_argument(export)

    padded = subcommands.add_parser(
        "export-padded", help="bundle a uniform runtime and logical layout"
    )
    padded.add_argument("schedule")
    padded.add_argument(
        "--max-work-items", type=int, default=DEFAULT_MESSAGE_WORK_ITEMS
    )
    _xml_arguments(padded)
    padded.set_defaults(handler=_export_padded)
    _output_argument(padded)
    padded_replay = subcommands.add_parser(
        "replay-padded",
        help="replay a padded bundle with logical inputs",
    )
    padded_replay.add_argument("artifact")
    padded_replay.add_argument("--inputs", required=True)
    padded_replay.add_argument("--elements-per-chunk", type=int, default=1)
    padded_replay.add_argument("--element-bytes", type=int, default=4)
    padded_replay.add_argument(
        "--max-work-items", type=int, default=DEFAULT_MESSAGE_WORK_ITEMS
    )
    padded_replay.set_defaults(handler=_replay_padded)
    _output_argument(padded_replay)
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        args.handler(args)
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
