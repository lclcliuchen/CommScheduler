# Licensed under the MIT License.

"""Command-line interface for topology, validation, simulation, and export."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import (
    CatalogQuery,
    Collective,
    Request,
    Topology,
    compile_hierarchical_plan,
    compile_plan,
    compile_program,
    compose_plans,
    expand_plan_instances,
    export_msccl_xml,
    load_runtime_catalog,
    parse_nvidia_smi_topology,
    read_hierarchy,
    read_msccl_xml,
    read_program,
    simulate,
    simulate_runtime_program,
    validate,
    validate_runtime_program,
)
from .composition import DEFAULT_COMPOSITION_WORK_ITEMS
from .io import (
    export_csv,
    export_dot,
    plan_document,
    read_custom_collective,
    read_plan,
    read_topology,
    topology_document,
)
from .replication import DEFAULT_MAX_WORK_ITEMS
from .runtime_reader import MAX_XML_BYTES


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


def _import_topology(args):
    capture = (
        sys.stdin.read()
        if args.capture == "-"
        else Path(args.capture).read_text(encoding="utf-8")
    )
    imported = parse_nvidia_smi_topology(capture)
    _write_json(args.output, topology_document(imported.topology))


def _plan(args):
    if args.spec is None:
        request = Request(args.collective, args.chunks, args.root)
    else:
        if args.topology == args.spec == "-":
            raise ValueError("only one input document can come from standard input")
        request = read_custom_collective(_read(args.spec))
    topology = read_topology(_read(args.topology))
    plan = compile_plan(
        topology,
        request,
        routing=args.routing,
        max_rounds=args.max_rounds,
        timeout_ms=args.timeout_ms,
    )
    validate(plan)
    _write_json(args.output, plan_document(plan))


def _plan_hierarchical(args):
    if args.topology == args.hierarchy == "-":
        raise ValueError("only one input document can come from standard input")
    topology = read_topology(_read(args.topology))
    groups = read_hierarchy(_read(args.hierarchy))
    plan = compile_hierarchical_plan(
        topology, Request(args.collective, args.chunks), groups, fallback=args.fallback
    )
    _write_json(args.output, plan_document(plan))


def _check(args):
    plan = read_plan(_read(args.schedule))
    report = asdict(validate(plan))
    group_peaks = report.pop("capacity_group_peaks")
    if group_peaks:
        report["capacity_group_peaks"] = dict(group_peaks)
    _write_json(args.output, report)


def _simulate(args):
    if args.schedule == args.inputs == "-":
        raise ValueError("only one input document can come from standard input")
    plan = read_plan(_read(args.schedule))
    _write_json(args.output, simulate(plan, _read(args.inputs)))


def _expand(args):
    plan = expand_plan_instances(
        read_plan(_read(args.schedule)),
        args.instances,
        layout=args.layout,
        max_work_items=args.max_work_items,
    )
    _write_json(args.output, plan_document(plan))


def _compose(args):
    if (*args.schedules, args.spec).count("-") > 1:
        raise ValueError("only one input document can come from standard input")
    stages = tuple(read_plan(_read(path)) for path in args.schedules)
    request = (
        read_custom_collective(_read(args.spec)) if args.spec is not None else None
    )
    plan = compose_plans(stages, request=request, max_work_items=args.max_work_items)
    _write_json(args.output, plan_document(plan))


def _runtime(args):
    if (args.xml, args.spec, args.inputs).count("-") > 1:
        raise ValueError("only one input document can come from standard input")
    if args.xml == "-":
        document = sys.stdin.buffer.read(MAX_XML_BYTES + 1)
    else:
        with Path(args.xml).open("rb") as stream:
            document = stream.read(MAX_XML_BYTES + 1)
    program = read_msccl_xml(document)
    request = (
        read_custom_collective(_read(args.spec)) if args.spec is not None else None
    )
    if args.inputs is None:
        result = validate_runtime_program(program, request=request)
    else:
        result = simulate_runtime_program(program, _read(args.inputs), request=request)
    _write_json(args.output, asdict(result))


def _select_runtime(args):
    if args.spec == args.topology == "-":
        raise ValueError("only one input document can come from standard input")
    request = (
        read_custom_collective(_read(args.spec)) if args.spec is not None else None
    )
    topology = (
        read_topology(_read(args.topology)) if args.topology is not None else None
    )
    query = CatalogQuery(
        args.collective,
        args.ranks,
        args.count,
        args.element_bytes,
        inplace=args.inplace,
        request=request,
        topology=topology,
    )
    catalog = load_runtime_catalog(args.catalog)
    matches = catalog.inspect(query)
    selected = next(
        (entry for entry, match in zip(catalog.entries, matches) if match.selected),
        None,
    )
    _write_json(
        "-",
        {
            "message_bytes": query.message_bytes,
            "selected": (
                {"id": selected.id, "asset": selected.asset, "sha256": selected.sha256}
                if selected is not None
                else None
            ),
            "matches": [asdict(match) for match in matches],
        },
    )


def _xml_content(plan, args):
    options = {}
    if args.channels is not None:
        options["channels"] = args.channels
    if args.max_bytes is not None:
        options["max_bytes"] = args.max_bytes
    if args.compact:
        options["compact"] = True
    return export_msccl_xml(plan, **options)


def _check_xml_options(args):
    if args.format != "msccl-xml" and (
        args.channels is not None or args.max_bytes is not None or args.compact
    ):
        raise ValueError(
            "--channels, --max-bytes, and --compact require msccl-xml format"
        )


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
    if args.format == "msccl-xml":
        _write(args.output, _xml_content(plan, args))
    else:
        _write_json(args.output, plan_document(plan))


def _export(args):
    plan = read_plan(_read(args.schedule))
    _check_xml_options(args)
    if args.format == "msccl-xml":
        content = _xml_content(plan, args)
    else:
        validate(plan)
        render = export_csv if args.format == "csv" else export_dot
        content = render(plan)
    _write(args.output, content)


def _output_argument(parser):
    parser.add_argument(
        "-o", "--output", default="-", help="output path (default: stdout)"
    )


def _xml_arguments(parser):
    parser.add_argument(
        "--compact",
        action="store_true",
        help="try zero-scratch fusion for one-channel schedules",
    )
    parser.add_argument(
        "--channels", type=int, help="maximum MSCCL XML channels (default: 1)"
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        help="exclusive MSCCL XML message size limit (default: 128 MiB)",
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


def _parser():
    parser = argparse.ArgumentParser(
        prog="msccl", description="Compile and verify collective schedules offline"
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

    imported = subcommands.add_parser(
        "import-topology", help="read a saved NVIDIA GPU topology matrix"
    )
    imported.add_argument("capture", help="path to an nvidia-smi topo -m capture")
    imported.set_defaults(handler=_import_topology)
    _output_argument(imported)

    plan = subcommands.add_parser(
        "plan", help="compile a collective against a topology"
    )
    plan.add_argument("collective", choices=tuple(kind.value for kind in Collective))
    plan.add_argument("--chunks", type=int, default=1)
    plan.add_argument("--root", type=int, help="source rank for broadcast")
    plan.set_defaults(spec=None)
    _plan_arguments(plan)

    custom = subcommands.add_parser(
        "plan-custom",
        help="compile outputs defined by an input provenance specification",
    )
    custom.add_argument("spec", help="path to a v2 custom collective JSON document")
    _plan_arguments(custom)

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
    hierarchical.set_defaults(handler=_plan_hierarchical)
    _output_argument(hierarchical)

    authored = subcommands.add_parser(
        "compile", help="compile an explicitly authored schedule program"
    )
    authored.add_argument("program", help="path to a v2 program JSON document")
    authored.add_argument(
        "--topology", required=True, help="path to a v2 topology JSON document"
    )
    authored.add_argument(
        "--format", choices=("schedule", "msccl-xml"), default="schedule"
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
    _xml_arguments(authored)
    authored.set_defaults(handler=_compile)
    _output_argument(authored)

    check = subcommands.add_parser(
        "check", help="validate a schedule and report its resource usage"
    )
    check.add_argument("schedule")
    check.set_defaults(handler=_check)
    _output_argument(check)

    simulation = subcommands.add_parser(
        "simulate", help="execute a schedule with per-rank numeric inputs"
    )
    simulation.add_argument("schedule")
    simulation.add_argument(
        "--inputs", required=True, help="path to a JSON array of per-rank input arrays"
    )
    simulation.set_defaults(handler=_simulate)
    _output_argument(simulation)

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

    check_xml = subcommands.add_parser(
        "check-xml", help="verify a Simple MSCCL XML program"
    )
    simulate_xml = subcommands.add_parser(
        "simulate-xml", help="replay one Simple MSCCL XML iteration on a CPU"
    )
    for command in (check_xml, simulate_xml):
        command.add_argument("xml", help="MSCCL runtime XML file or - for stdin")
        command.add_argument("--spec", help="v2 custom collective specification")
        command.set_defaults(handler=_runtime, inputs=None)
        _output_argument(command)
    simulate_xml.add_argument(
        "--inputs", required=True, help="JSON array of per-rank numeric inputs"
    )

    selection = subcommands.add_parser(
        "select-runtime", help="explain which verified catalog program matches a call"
    )
    selection.add_argument("catalog", type=Path, help="local runtime catalog JSON")
    selection.add_argument("collective", help="collective name or custom")
    selection.add_argument("--ranks", type=int, required=True)
    selection.add_argument(
        "--count", type=int, required=True, help="call element count"
    )
    selection.add_argument("--element-bytes", type=int, required=True)
    selection.add_argument("--inplace", action="store_true")
    selection.add_argument("--spec", help="v2 custom collective specification")
    selection.add_argument("--topology", help="check required directed links")
    selection.set_defaults(handler=_select_runtime)

    export = subcommands.add_parser(
        "export", help="render a verified schedule as CSV, DOT, or MSCCL XML"
    )
    export.add_argument("schedule")
    export.add_argument("--format", required=True, choices=("csv", "dot", "msccl-xml"))
    _xml_arguments(export)
    export.set_defaults(handler=_export)
    _output_argument(export)
    return parser


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        args.handler(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
