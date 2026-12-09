import unittest
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from graphlib import CycleError, TopologicalSorter
from xml.etree import ElementTree as XML

from commscheduler import (
    CapacityGroup,
    CustomRequest,
    Link,
    Plan,
    Reduce,
    Request,
    Slot,
    Topology,
    Transfer,
    compile_plan,
    export_commscheduler_xml,
    replay_plan,
)
from commscheduler.check import _expected


@dataclass(frozen=True)
class _Instruction:
    kind: str
    count: int
    source: tuple[int, str, int]
    target: tuple[int, str, int]
    dependency: tuple[int, int, int] | None
    publishes: bool


def _read_program(document):
    root = XML.fromstring(document)
    ranks = int(root.attrib["ngpus"])
    channels = int(root.attrib["nchannels"])
    if (root.tag, root.attrib["proto"], root.attrib["inplace"]) != (
        "algo",
        "Simple",
        "0",
    ):
        raise ValueError("unexpected runtime dialect")

    commands = {}
    order = {}
    sizes = {}
    traffic = defaultdict(dict)
    for rank, gpu in enumerate(root.findall("gpu")):
        if int(gpu.attrib["id"]) != rank:
            raise ValueError("rank IDs must be consecutive")
        sizes[rank] = {buffer: int(gpu.attrib[f"{buffer}_chunks"]) for buffer in "ios"}
        for block, tb in enumerate(gpu.findall("tb")):
            if int(tb.attrib["id"]) != block:
                raise ValueError("block IDs must be consecutive within a GPU")
            channel = int(tb.attrib["chan"])
            send, recv = int(tb.attrib["send"]), int(tb.attrib["recv"])
            if not 0 <= channel < channels or any(
                peer < -1 or peer >= ranks or peer == rank for peer in (send, recv)
            ):
                raise ValueError("invalid runtime channel or peer")
            previous = None
            for index, step in enumerate(tb.findall("step")):
                sid = (rank, block, index)
                data = step.attrib
                opcode, count = data["type"], int(data["cnt"])
                if int(data["s"]) != index or opcode not in {
                    "s",
                    "r",
                    "cpy",
                    "re",
                    "nop",
                }:
                    raise ValueError("invalid runtime instruction")
                dependency = (
                    (rank, int(data["depid"]), int(data["deps"]))
                    if int(data["depid"]) >= 0
                    else None
                )
                if (opcode == "nop" and (count or dependency is None)) or (
                    opcode != "nop" and not 1 <= count <= 71
                ):
                    raise ValueError("invalid runtime instruction count")
                cmd = _Instruction(
                    opcode,
                    count,
                    (rank, data["srcbuf"], int(data["srcoff"])),
                    (rank, data["dstbuf"], int(data["dstoff"])),
                    dependency,
                    data["hasdep"] == "1",
                )
                commands[sid] = cmd
                order[sid] = (() if previous is None else (previous,)) + (
                    () if dependency is None else (dependency,)
                )
                previous = sid
                if opcode in {"s", "r"}:
                    peer = send if opcode == "s" else recv
                    if peer < 0:
                        raise ValueError("point-to-point instruction needs a peer")
                    link = (
                        (channel, rank, peer)
                        if opcode == "s"
                        else (channel, peer, rank)
                    )
                    queue = traffic[link].setdefault(opcode, (block, []))
                    if queue[0] != block:
                        raise ValueError(
                            "ambiguous matching across threadblocks on one peer channel"
                        )
                    queue[1].append(sid)
    if len(sizes) != ranks:
        raise ValueError("wrong GPU count")
    return commands, order, sizes, traffic


def _program_events(commands, order, traffic):
    events = {sid: sid for sid in commands}
    actions = {sid: cmd for sid, cmd in commands.items()}
    for pair in traffic.values():
        sends = pair.get("s", (None, ()))[1]
        receives = pair.get("r", (None, ()))[1]
        if len(sends) != len(receives):
            raise ValueError("runtime sends and receives do not pair")
        for send, receive in zip(sends, receives, strict=True):
            before, after = commands[send], commands[receive]
            if before.count != after.count:
                raise ValueError("paired runtime transfer counts differ")
            events[receive] = send
            actions[send] = replace(before, kind="cpy", target=after.target)
            del actions[receive]

    prerequisites = {node: set() for node in actions}
    for sid, predecessors in order.items():
        command = commands[sid]
        writer = command.dependency
        if writer is not None and (
            writer not in commands
            or not commands[writer].publishes
            or commands[writer].kind == "nop"
        ):
            raise ValueError("runtime wait lacks a valid producer flag")
        prerequisites[events[sid]].update(events[node] for node in predecessors)
    return actions, prerequisites


def _replay(document, inputs):
    """Execute emitted XML using FIFO link pairing, then check memory ordering."""
    commands, order, sizes, traffic = _read_program(document)
    actions, dependencies = _program_events(commands, order, traffic)
    try:
        ready = tuple(TopologicalSorter(dependencies).static_order())
    except CycleError as error:
        raise ValueError("runtime dependency cycle") from error

    values, writers = {}, {}
    readers = defaultdict(set)
    for rank, row in enumerate(inputs):
        if len(row) != sizes[rank]["i"]:
            raise ValueError("wrong runtime input size")
        for index, value in enumerate(row):
            values[rank, "i", index] = value, Counter({Slot(rank, index): 1})

    def region(address, count):
        rank, buffer, offset = address
        if not 0 <= offset <= sizes[rank][buffer] - count:
            raise ValueError("runtime address is outside the declared buffer")
        return [(rank, buffer, index) for index in range(offset, offset + count)]

    ancestors = {}
    for event in ready:
        prior = set(dependencies[event])
        for dependency in dependencies[event]:
            prior.update(ancestors[dependency])
        ancestors[event] = prior
        operation = actions[event]
        if operation.kind == "nop":
            continue

        def read(address):
            if address not in values or (
                address in writers and writers[address] not in prior
            ):
                raise ValueError("runtime read lacks a happens-before writer")
            readers[address].add(event)
            return values[address]

        sources = [
            read(address) for address in region(operation.source, operation.count)
        ]
        for address, (value, origins) in zip(
            region(operation.target, operation.count), sources, strict=True
        ):
            if address[1] == "i" or readers[address] - prior - {event}:
                raise ValueError(
                    "runtime write races a read or targets the input buffer"
                )
            if address in writers and writers[address] not in prior:
                raise ValueError("runtime write races a prior writer")
            if operation.kind == "re":
                accumulator, contributing = read(address)
                value += accumulator
                origins = origins + contributing
            values[address] = value, origins
            writers[address] = event
            readers[address].clear()

    output = tuple(
        tuple(values[rank, "o", offset] for offset in range(size["o"]))
        for rank, size in sizes.items()
    )
    return tuple(tuple(value for value, _ in row) for row in output), tuple(
        tuple(origins for _, origins in row) for row in output
    )


class RuntimeXMLTests(unittest.TestCase):
    def assert_replays_plan(self, plan, inputs, **options):
        xml = export_commscheduler_xml(plan, **options)
        values, origins = _replay(xml, inputs)
        self.assertEqual(values, replay_plan(plan, inputs).values)
        self.assertEqual(
            origins,
            tuple(
                tuple(_expected(plan, rank, index) for index in range(len(row)))
                for rank, row in enumerate(plan.outputs)
            ),
        )
        return XML.fromstring(xml)

    def test_all_collectives_replay_from_xml_on_multiple_topologies_and_channels(self):
        for shape in ("line", "ring", "complete"):
            topology = Topology.preset(shape, 3)
            for kind in ("allgather", "alltoall", "allreduce", "reduce-scatter"):
                with self.subTest(topology=shape, collective=kind):
                    request = Request(kind, 2)
                    plan = compile_plan(topology, request, routing="compare")
                    inputs = [
                        tuple(
                            rank * 17 + index
                            for index in range(request.input_count(3, rank))
                        )
                        for rank in range(3)
                    ]
                    root = self.assert_replays_plan(plan, inputs, channels=2)
                    self.assertEqual(root.attrib["coll"], kind.replace("-", "_"))
                    self.assertEqual(
                        root.attrib["nchunksperloop"],
                        "2" if kind == "allreduce" else "6",
                    )
                    self.assertEqual(root.attrib["nchannels"], "2")

    def test_contiguous_transfer_counts_split_at_the_runtime_limit(self):
        topology = Topology.preset("complete", 2, capacity=73)
        plan = compile_plan(topology, Request("allgather", 73))
        root = self.assert_replays_plan(plan, [tuple(range(73)), tuple(range(73, 146))])
        for operation in ("s", "r"):
            counts = [
                int(step.attrib["cnt"])
                for step in root.findall(f".//step[@type='{operation}']")
            ]
            self.assertEqual(counts, [71, 2, 71, 2])

    def test_large_custom_reductions_preserve_the_accumulator_across_copy_checkpoints(
        self,
    ):
        topology = Topology(2, ())
        size = 18
        sources = tuple(
            tuple(Slot(rank, index) for index in range(size)) for rank in range(2)
        )
        spec = CustomRequest((size, size), tuple((row,) * size for row in sources))
        plan = Plan(
            topology,
            spec,
            (tuple(Reduce(row, Slot(rank, size)) for rank, row in enumerate(sources)),),
            ((size,) * size,) * 2,
        )
        root = self.assert_replays_plan(
            plan, [tuple(range(size)), tuple(range(2, size + 2))]
        )
        self.assertEqual(root.attrib["coll"], "custom")
        self.assertEqual(
            [gpu.attrib["s_chunks"] for gpu in root.findall("gpu")], ["1", "1"]
        )

    def test_uniform_custom_buffers_may_be_empty_on_one_side_of_a_rank(self):
        topology = Topology(2, (Link(0, 1),))
        spec = CustomRequest((2, 0), ((), ((Slot(0, 0),), (Slot(0, 1),))))
        root = self.assert_replays_plan(compile_plan(topology, spec), [[4, 8], []])
        self.assertEqual(root.attrib["nchunksperloop"], "2")
        self.assertEqual(
            [
                (gpu.attrib["i_chunks"], gpu.attrib["o_chunks"])
                for gpu in root.findall("gpu")
            ],
            [("2", "0"), ("0", "2")],
        )

    def test_shared_link_plan_keeps_its_data_dependencies(self):
        topology = Topology(
            2, (Link(0, 1), Link(1, 0)), (CapacityGroup("duplex", 1, ((0, 1), (1, 0))),)
        )
        plan = compile_plan(topology, Request("allreduce", 2))
        self.assert_replays_plan(plan, [[8, 4], [2, 9]])

    def test_replay_fails_for_an_unpaired_message_or_removed_forwarding_wait(self):
        plan = compile_plan(Topology.preset("line", 3), Request("allgather", 1))
        xml = export_commscheduler_xml(plan)
        root = XML.fromstring(xml)
        receive = root.find(".//step[@type='r']")
        receive.set("cnt", "2")
        with self.assertRaisesRegex(
            ValueError, "paired runtime transfer counts differ"
        ):
            _replay(XML.tostring(root), [[1], [2], [3]])

        root = XML.fromstring(xml)
        blocked = next(
            step
            for step in root.findall(".//step[@type='s']")
            if step.attrib["depid"] != "-1"
        )
        blocked.set("depid", "-1")
        blocked.set("deps", "-1")
        with self.assertRaisesRegex(ValueError, "lacks a happens-before writer"):
            _replay(XML.tostring(root), [[1], [2], [3]])

    def test_rejects_unsupported_runtime_layouts_and_unverified_schedules(self):
        topology = Topology.preset("line", 2)
        broadcast = compile_plan(topology, Request("broadcast", 1, 0))
        with self.assertRaisesRegex(ValueError, "fixed root"):
            export_commscheduler_xml(broadcast)
        asymmetric = CustomRequest((2, 1), ((), ((Slot(0, 0),),)))
        with self.assertRaisesRegex(ValueError, "common chunk count"):
            export_commscheduler_xml(compile_plan(topology, asymmetric))
        gather = compile_plan(topology, Request("allgather", 1))
        with self.assertRaisesRegex(ValueError, "channels must be an integer"):
            export_commscheduler_xml(gather, channels=0)
        with self.assertRaisesRegex(ValueError, "max_bytes must exceed"):
            export_commscheduler_xml(gather, max_bytes=2)
        bad = replace(gather, rounds=((Transfer(Slot(0, 9), Slot(1, 1)),),))
        with self.assertRaisesRegex(ValueError, "reads unavailable"):
            export_commscheduler_xml(bad)

    def test_dense_peer_schedule_requires_available_runtime_channels(self):
        topology = Topology.preset("complete", 33)
        plan = compile_plan(topology, Request("allgather", 1))
        with self.assertRaisesRegex(ValueError, "channel peer limit"):
            export_commscheduler_xml(plan)
        root = self.assert_replays_plan(
            plan, [(rank,) for rank in range(33)], channels=2
        )
        self.assertEqual(root.attrib["nchannels"], "2")
