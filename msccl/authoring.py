# Licensed under the MIT License.

"""Compile explicitly authored dataflow into a verifier-compatible plan."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from enum import StrEnum
from graphlib import CycleError, TopologicalSorter
from heapq import heappop, heappush
from math import prod

from .authoring_exact import _exact_positions
from .check import validate
from .io import _array, _read_request, _record, _request_document
from .model import (
    CustomRequest,
    Plan,
    Reduce,
    Request,
    Slot,
    Topology,
    Transfer,
    _integer,
)

PROGRAM_FORMAT = "msccl.program/v2"
_MAX_ROUNDS = 100_000


class DType(StrEnum):
    INT8 = "int8"
    UINT8 = "uint8"
    INT32 = "int32"
    UINT32 = "uint32"
    INT64 = "int64"
    UINT64 = "uint64"
    FLOAT16 = "float16"
    FLOAT32 = "float32"
    FLOAT64 = "float64"
    BFLOAT16 = "bfloat16"


def _name(value, description):
    if (
        not isinstance(value, str)
        or not value
        or not value.isprintable()
        or value != value.strip()
    ):
        raise ValueError(
            f"{description} must be a nonempty printable string without surrounding whitespace"
        )


def _sequence(value, description):
    if not isinstance(value, (tuple, list)):
        raise ValueError(f"{description} must be a tuple or list")
    return tuple(value)


def _names(value, description):
    names = _sequence(value, description)
    for name in names:
        _name(name, description)
    return names


@dataclass(frozen=True, slots=True)
class TensorSpec:
    """Declare a numeric tensor divided into equal, contiguous chunks."""

    name: str
    dtype: DType
    shape: tuple[int, ...]
    chunks: int = 1

    def __post_init__(self):
        _name(self.name, "tensor name")
        try:
            dtype = DType(self.dtype)
        except ValueError as error:
            raise ValueError(f"unsupported tensor dtype {self.dtype!r}") from error
        shape = _sequence(self.shape, "tensor shape")
        for dimension in shape:
            _integer(dimension, "tensor dimension", 1)
        _integer(self.chunks, "tensor chunk count", 1)
        if prod(shape) % self.chunks:
            raise ValueError(
                "tensor element count must be divisible by its chunk count"
            )
        object.__setattr__(self, "dtype", dtype)
        object.__setattr__(self, "shape", shape)

    @property
    def chunk_elements(self) -> int:
        return prod(self.shape) // self.chunks


@dataclass(frozen=True, slots=True)
class InputValue:
    """Bind a value on a rank to a tensor chunk before round zero."""

    name: str
    rank: int
    tensor: str
    chunk: int

    def __post_init__(self):
        _name(self.name, "input name")
        _name(self.tensor, "input tensor name")
        _integer(self.rank, "input rank", 0)
        _integer(self.chunk, "input chunk index", 0)


def _check_timing(op):
    _name(op.name, "operation name")
    after = _names(op.after, "operation prerequisites")
    if len(set(after)) != len(after):
        raise ValueError(f"operation {op.name!r} repeats a prerequisite")
    object.__setattr__(op, "after", after)
    for field in ("round", "deadline"):
        value = getattr(op, field)
        if value is not None:
            _integer(value, f"operation {field}", 0)
            if value >= _MAX_ROUNDS:
                raise ValueError(f"operation {field} must be less than {_MAX_ROUNDS}")
    if op.round is not None and op.deadline is not None and op.round > op.deadline:
        raise ValueError(f"operation {op.name!r} fixed round exceeds its deadline")


@dataclass(frozen=True, slots=True)
class Send:
    """Copy a value to a neighboring rank and name the result."""

    name: str
    source: str
    target: int
    after: tuple[str, ...] = ()
    round: int | None = None
    deadline: int | None = None

    def __post_init__(self):
        _check_timing(self)
        _name(self.source, "send source")
        _integer(self.target, "send target rank", 0)

    @property
    def sources(self) -> tuple[str, ...]:
        return (self.source,)


@dataclass(frozen=True, slots=True)
class Sum:
    """Sum distinct contributions to the same chunk on one rank."""

    name: str
    sources: tuple[str, ...]
    after: tuple[str, ...] = ()
    round: int | None = None
    deadline: int | None = None

    def __post_init__(self):
        _check_timing(self)
        sources = _names(self.sources, "sum sources")
        if len(sources) < 2 or len(set(sources)) != len(sources):
            raise ValueError("sum requires at least two distinct source names")
        object.__setattr__(self, "sources", sources)


@dataclass(frozen=True, slots=True)
class ScheduleProgram:
    """A named program and the collective semantics it must implement."""

    request: Request | CustomRequest
    tensors: tuple[TensorSpec, ...]
    inputs: tuple[InputValue, ...]
    operations: tuple[Send | Sum, ...]
    outputs: tuple[tuple[str, ...], ...]

    def __post_init__(self):
        if not isinstance(self.request, (Request, CustomRequest)):
            raise ValueError("program requires a collective request")
        for field, record in (
            ("tensors", TensorSpec),
            ("inputs", InputValue),
            ("operations", (Send, Sum)),
        ):
            values = _sequence(getattr(self, field), field)
            if any(not isinstance(value, record) for value in values):
                raise ValueError(f"invalid program {field} records")
            object.__setattr__(self, field, values)
        outputs = tuple(
            _names(row, "output names")
            for row in _sequence(self.outputs, "output rows")
        )
        object.__setattr__(self, "outputs", outputs)


@dataclass(frozen=True, slots=True)
class _Value:
    slot: Slot
    chunk: tuple[str, int]
    origins: frozenset[Slot]


def _unique(items):
    records = {item.name: item for item in items}
    if len(records) != len(items):
        raise ValueError("program names must be unique within their namespace")
    return records


def _dependency_graph(inputs, operations):
    graph = {}
    for name, op in operations.items():
        for source in op.sources:
            if source not in inputs and source not in operations:
                raise ValueError(f"operation {name!r} reads unknown value {source!r}")
        for prerequisite in op.after:
            if prerequisite not in operations:
                raise ValueError(
                    f"operation {name!r} depends on unknown operation {prerequisite!r}"
                )
        graph[name] = tuple(
            dict.fromkeys(
                tuple(source for source in op.sources if source in operations)
                + op.after,
            )
        )
    return graph


def _bind_inputs(program, tensors, ranks):
    bound = {}
    layouts = set()
    counts = [0] * ranks
    for value in program.inputs:
        tensor = tensors.get(value.tensor)
        if tensor is None or value.chunk >= tensor.chunks:
            raise ValueError(
                f"input {value.name!r} references an unknown tensor chunk {value.tensor!r}:{value.chunk}"
            )
        if value.rank >= ranks:
            raise ValueError(f"input {value.name!r} is outside the topology")
        layouts.add((tensor.dtype, tensor.chunk_elements))
        slot = Slot(value.rank, counts[value.rank])
        counts[value.rank] += 1
        bound[value.name] = _Value(
            slot, (value.tensor, value.chunk), frozenset((slot,))
        )
    if len(layouts) > 1:
        raise ValueError("input chunks must share a scalar dtype and element count")
    for rank, count in enumerate(counts):
        expected = program.request.input_count(ranks, rank)
        if count != expected:
            raise ValueError(
                f"input count for rank {rank} is {count}, expected {expected}"
            )
    return bound, counts


def _bind_operation(op, bound, counts, links):
    operands = tuple(bound[name] for name in op.sources)
    first = operands[0]
    if isinstance(op, Send):
        edge = first.slot.rank, op.target
        if edge not in links:
            raise ValueError(
                f"send {op.name!r} requires missing directed link {edge[0]}->{edge[1]}"
            )
        target = Slot(op.target, counts[op.target])
        return Transfer(first.slot, target), _Value(target, first.chunk, first.origins)

    sources = tuple(value.slot for value in operands)
    if any(slot.rank != first.slot.rank for slot in sources):
        raise ValueError(f"sum {op.name!r} requires all operands on the same rank")
    if any(value.chunk != first.chunk for value in operands):
        raise ValueError(f"sum {op.name!r} mixes logical tensor chunks")
    origins = frozenset().union(*(value.origins for value in operands))
    if len(origins) != sum(len(value.origins) for value in operands):
        raise ValueError(f"sum {op.name!r} repeats an original input contribution")
    target = Slot(first.slot.rank, counts[first.slot.rank])
    return Reduce(sources, target), _Value(target, first.chunk, origins)


def _bind_outputs(outputs, bound, ranks):
    if len(outputs) != ranks:
        raise ValueError(f"program requires {ranks} output rows")
    indices = []
    for rank, row in enumerate(outputs):
        slots = []
        for name in row:
            value = bound.get(name)
            if value is None:
                raise ValueError(
                    f"rank {rank} output references unknown value {name!r}"
                )
            if value.slot.rank != rank:
                raise ValueError(
                    f"rank {rank} cannot output {name!r} from rank {value.slot.rank}"
                )
            slots.append(value.slot.index)
        indices.append(tuple(slots))
    return tuple(indices)


def _deadlines(graph, order, operations):
    latest = {}
    for name, op in operations.items():
        upper = op.deadline if op.deadline is not None else _MAX_ROUNDS - 1
        latest[name] = op.round if op.round is not None else upper
    for name in reversed(order):
        fixed = operations[name].round
        if latest[name] < 0 or (fixed is not None and fixed > latest[name]):
            raise ValueError(f"operation {name!r} cannot precede its dependent rounds")
        for prerequisite in graph[name]:
            latest[prerequisite] = min(latest[prerequisite], latest[name] - 1)
    return latest


def _place_operations(graph, operations, lowered, resources, latest):
    usage = defaultdict(Counter)
    for name, op in operations.items():
        if op.round is None:
            continue
        for resource in resources[name]:
            usage[op.round][resource] += 1
            if usage[op.round][resource] > resource.capacity:
                raise ValueError(
                    f"fixed round {op.round} exceeds capacity for {resource!r}"
                )

    declared = tuple(operations)
    positions = {name: index for index, name in enumerate(declared)}
    pending = TopologicalSorter(graph)
    pending.prepare()
    ready = []
    scheduled = {}
    rounds = []
    while pending.is_active():
        for name in pending.get_ready():
            heappush(ready, (latest[name], positions[name]))
        _, index = heappop(ready)
        name = declared[index]
        fixed = operations[name].round
        earliest = max((scheduled[parent] + 1 for parent in graph[name]), default=0)
        if fixed is None:
            round_index = earliest
            while round_index <= latest[name] and any(
                usage[round_index][resource] >= resource.capacity
                for resource in resources[name]
            ):
                round_index += 1
        else:
            round_index = fixed
        if not earliest <= round_index <= latest[name]:
            raise ValueError(
                f"operation {name!r} cannot fit its dependencies and capacity by round {latest[name]}"
            )
        if fixed is None:
            usage[round_index].update(resources[name])
        while len(rounds) <= round_index:
            rounds.append([])
        rounds[round_index].append(lowered[name])
        scheduled[name] = round_index
        pending.done(name)
    return tuple(tuple(round_) for round_ in rounds)


def _exact_rounds(
    graph, order, operations, lowered, resources, latest, *, max_rounds, timeout_ms
):
    pins = {name: op.round for name, op in operations.items() if op.round is not None}
    count, positions = _exact_positions(
        graph,
        order,
        pins,
        latest,
        resources,
        max_rounds=max_rounds,
        timeout_ms=timeout_ms,
        round_limit=_MAX_ROUNDS,
    )
    rounds = [[] for _ in range(count)]
    if positions.keys() != operations.keys():
        raise RuntimeError("exact authoring solver omitted authored operations")
    for name, operation in operations.items():
        position = positions[name]
        if (
            not 0 <= position < count
            or (operation.round is not None and position != operation.round)
            or (operation.deadline is not None and position > operation.deadline)
            or any(positions[parent] >= position for parent in graph[name])
        ):
            raise RuntimeError(
                f"exact authoring solver violated timing for operation {name!r}"
            )
        rounds[position].append(lowered[name])
    if count and not rounds[-1]:
        raise RuntimeError(
            "exact authoring solver returned a witness shorter than the proved minimum"
        )
    return tuple(tuple(round_) for round_ in rounds)


def compile_program(
    topology: Topology,
    program: ScheduleProgram,
    *,
    scheduling: str = "greedy",
    max_rounds: int | None = None,
    timeout_ms: int | None = None,
) -> Plan:
    """Place authored operations greedily or prove the minimum round count."""
    if scheduling not in ("greedy", "exact"):
        raise ValueError(f"unknown authored scheduling strategy {scheduling!r}")
    if scheduling == "greedy" and (max_rounds is not None or timeout_ms is not None):
        raise ValueError("max_rounds and timeout_ms require exact authored scheduling")
    if not isinstance(topology, Topology) or not isinstance(program, ScheduleProgram):
        raise ValueError("compilation requires a Topology and a ScheduleProgram")
    program.request.check_ranks(topology.ranks)
    tensors = _unique(program.tensors)
    inputs = _unique(program.inputs)
    operations = _unique(program.operations)
    if inputs.keys() & operations.keys():
        raise ValueError("inputs and operations must have distinct value names")
    graph = _dependency_graph(inputs, operations)
    try:
        order = tuple(TopologicalSorter(graph).static_order())
    except CycleError as error:
        raise ValueError(
            f"operation dependency cycle: {' -> '.join(error.args[1])}"
        ) from error
    bound, counts = _bind_inputs(program, tensors, topology.ranks)
    lowered = {}
    resources = {}
    links = {(link.source, link.target): link for link in topology.links}
    groups = topology.groups_by_link()
    for name in order:
        op, value = _bind_operation(operations[name], bound, counts, links)
        bound[name] = value
        counts[value.slot.rank] += 1
        lowered[name] = op
        resources[name] = ()
        if isinstance(op, Transfer):
            edge = op.source.rank, op.target.rank
            resources[name] = (links[edge], *groups[edge])
    outputs = _bind_outputs(program.outputs, bound, topology.ranks)
    latest = _deadlines(graph, order, operations)
    if scheduling == "exact":
        rounds = _exact_rounds(
            graph,
            order,
            operations,
            lowered,
            resources,
            latest,
            max_rounds=max_rounds,
            timeout_ms=timeout_ms,
        )
    else:
        rounds = _place_operations(graph, operations, lowered, resources, latest)
    plan = Plan(topology, program.request, rounds, outputs)
    validate(plan)
    return plan


def _read_authored_operation(value):
    record = _record(
        value,
        "authored operation",
        ("kind", "name"),
        ("source", "target", "sources", "after", "round", "deadline"),
    )
    timing = {
        "after": _array(record.get("after", []), "operation prerequisites"),
        "round": record.get("round"),
        "deadline": record.get("deadline"),
    }
    if record["kind"] == "send":
        op = _record(
            record,
            "send",
            ("kind", "name", "source", "target"),
            ("after", "round", "deadline"),
        )
        return Send(op["name"], op["source"], op["target"], **timing)
    if record["kind"] == "sum":
        op = _record(
            record, "sum", ("kind", "name", "sources"), ("after", "round", "deadline")
        )
        return Sum(op["name"], _array(op["sources"], "sum sources"), **timing)
    raise ValueError(f"unknown authored operation kind {record['kind']!r}")


def read_program(value: object) -> ScheduleProgram:
    """Read a versioned program document already decoded from JSON."""
    obj = _record(
        value,
        "program",
        ("format", "request", "tensors", "inputs", "operations", "outputs"),
    )
    if obj["format"] != PROGRAM_FORMAT:
        raise ValueError(f"expected program format {PROGRAM_FORMAT}")
    tensors = tuple(
        TensorSpec(**_record(tensor, "tensor", ("name", "dtype", "shape"), ("chunks",)))
        for tensor in _array(obj["tensors"], "tensors")
    )
    inputs = tuple(
        InputValue(**_record(entry, "input", ("name", "rank", "tensor", "chunk")))
        for entry in _array(obj["inputs"], "inputs")
    )
    operations = tuple(
        _read_authored_operation(op) for op in _array(obj["operations"], "operations")
    )
    outputs = tuple(
        _array(row, "output row") for row in _array(obj["outputs"], "outputs")
    )
    return ScheduleProgram(
        _read_request(obj["request"]), tensors, inputs, operations, outputs
    )


def program_document(program: ScheduleProgram) -> dict:
    """Serialize the named program without assigning physical slots or rounds."""
    operations = []
    for op in program.operations:
        if isinstance(op, Send):
            record = {
                "kind": "send",
                "name": op.name,
                "source": op.source,
                "target": op.target,
            }
        else:
            record = {"kind": "sum", "name": op.name, "sources": list(op.sources)}
        if op.after:
            record["after"] = list(op.after)
        if op.round is not None:
            record["round"] = op.round
        if op.deadline is not None:
            record["deadline"] = op.deadline
        operations.append(record)
    return {
        "format": PROGRAM_FORMAT,
        "request": _request_document(program.request),
        "tensors": [
            {
                "name": spec.name,
                "dtype": spec.dtype.value,
                "shape": list(spec.shape),
                "chunks": spec.chunks,
            }
            for spec in program.tensors
        ],
        "inputs": [
            {
                "name": value.name,
                "rank": value.rank,
                "tensor": value.tensor,
                "chunk": value.chunk,
            }
            for value in program.inputs
        ],
        "operations": operations,
        "outputs": [list(row) for row in program.outputs],
    }
