import json
import unittest
from collections import Counter, deque
from itertools import permutations
from pathlib import Path
from xml.etree import ElementTree as XML

from test_cli import command
from test_runtime_xml import _replay

from commscheduler import (
    CustomRequest,
    Plan,
    Reduce,
    Request,
    Slot,
    Topology,
    Transfer,
    compile_plan,
    compile_program,
    export_commscheduler_xml,
    read_program,
    replay_plan,
    validate,
)
from commscheduler.check import _expected
from commscheduler.io import plan_document, read_topology

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
_PROGRAM = _EXAMPLES / "ring-program.json"
_TOPOLOGY = _EXAMPLES / "ring-shared-topology.json"
_RING_INPUTS = ((2, 13, 41), (3, 17, 43), (5, 19, 47))


def _ring_program():
    return compile_program(
        read_topology(json.loads(_TOPOLOGY.read_text())),
        read_program(json.loads(_PROGRAM.read_text())),
    )


def _replay_compact(document, iteration_inputs, rank_order=None):
    """Run the XML, with two-message FIFOs and overlapping loop iterations."""
    root = XML.fromstring(document)
    ranks = int(root.get("ngpus"))
    if root.get("proto") != "Simple" or root.get("nchannels") != "1":
        raise ValueError("compact replay requires one Simple channel")
    inplace = root.get("inplace") == "1"
    blocks, peers, layout = [], [], []
    queues = {}
    for rank, gpu in enumerate(root.findall("gpu")):
        if int(gpu.get("id")) != rank or gpu.get("s_chunks") != "0":
            raise ValueError("invalid GPU or scratch layout")
        layout.append({buffer: int(gpu.get(f"{buffer}_chunks")) for buffer in "io"})
        threadblocks = gpu.findall("tb")
        if len(threadblocks) > 1:
            raise ValueError("compact replay requires one threadblock per active rank")
        if not threadblocks:
            blocks.append([])
            peers.append((-1, -1))
            continue
        (tb,) = threadblocks
        send, recv = int(tb.get("send")), int(tb.get("recv"))
        if tb.get("chan") != "0" or tb.get("id") != "0":
            raise ValueError("invalid compact channel or threadblock ID")
        if send >= 0:
            queues.setdefault((rank, send), deque())
        if recv >= 0:
            queues.setdefault((recv, rank), deque())
        peers.append((send, recv))
        blocks.append(tb.findall("step"))
    if len(blocks) != ranks:
        raise ValueError("wrong compact rank count")

    memory = []
    for iteration in iteration_inputs:
        current = {}
        for rank, row in enumerate(iteration):
            if len(row) != layout[rank]["i"]:
                raise ValueError("wrong input shape")
            for offset, value in enumerate(row):
                current[rank, "i", offset] = value, Counter({Slot(rank, offset): 1})
        memory.append(current)

    def addresses(rank, step, field, count):
        buffer = step.get(f"{field}buf")
        offset = int(step.get(f"{field}off"))
        if not 0 <= offset <= layout[rank][buffer] - count:
            raise ValueError("compact step accesses an invalid address")
        return [(rank, buffer, index) for index in range(offset, offset + count)]

    cursors = [0] * ranks
    limits = [len(steps) * len(memory) for steps in blocks]
    sent, peak = Counter(), Counter()
    while cursors != limits:
        progressed = False
        for rank in range(ranks) if rank_order is None else rank_order:
            if cursors[rank] == limits[rank]:
                continue
            loop, index = divmod(cursors[rank], len(blocks[rank]))
            step = blocks[rank][index]
            kind, count = step.get("type"), int(step.get("cnt"))
            if int(step.get("s")) != index or (
                step.get("depid"),
                step.get("hasdep"),
            ) != ("-1", "0"):
                raise ValueError("compact step has unsupported inter-block dependency")
            receive = kind in {"r", "rrc", "rcs", "rrs", "rrcs"}
            send = kind in {"s", "rcs", "rrs", "rrcs"}
            if not (receive or send or kind == "cpy") or (kind != "cpy" and count != 1):
                raise ValueError("unexpected compact opcode or transfer count")
            outgoing, incoming = peers[rank]
            inbox, outbox = queues.get((incoming, rank)), queues.get((rank, outgoing))
            if (receive and inbox is None) or (send and outbox is None):
                raise ValueError("compact step requires an unmatched peer")
            if (receive and not inbox) or (send and len(outbox) == 2):
                continue
            result = []
            if receive:
                incoming_loop, result = inbox.popleft()
                if incoming_loop != loop:
                    raise ValueError("compact peer crossed transport iterations")
            if kind in {"s", "cpy", "rrc", "rrs", "rrcs"}:
                values = [
                    memory[loop][addr] for addr in addresses(rank, step, "src", count)
                ]
                if receive:
                    result = [
                        (value + prev, origins + prior)
                        for (value, origins), (prev, prior) in zip(
                            values, result, strict=True
                        )
                    ]
                else:
                    result = values
            if kind not in {"s", "rrs"}:
                for addr, value in zip(
                    addresses(rank, step, "dst", count), result, strict=True
                ):
                    if addr[1] == "i" and not inplace:
                        raise ValueError(
                            "compact out-of-place program overwrites input"
                        )
                    memory[loop][addr] = value
            if send:
                outbox.append((loop, result))
                sent[rank, outgoing] += count
                peak[rank, outgoing] = max(peak[rank, outgoing], len(outbox))
            cursors[rank] += 1
            progressed = True
        if not progressed:
            raise ValueError("compact peer FIFOs cannot make progress")
    if any(queues.values()):
        raise ValueError("compact execution left unreceived messages")

    buffer = "i" if inplace else "o"
    outputs = tuple(
        tuple(
            tuple(data[rank, buffer, index] for index in range(layout[rank][buffer]))
            for rank in range(ranks)
        )
        for data in memory
    )
    values = tuple(
        tuple(tuple(value for value, _ in row) for row in grid) for grid in outputs
    )
    origins = tuple(
        tuple(tuple(origin for _, origin in row) for row in grid) for grid in outputs
    )
    return values, origins, sent, peak


def _early_send_allgather(width, *, forward_together=True):
    """Each rank sends its own chunks ahead of forwarding the previous rank's."""
    ranks = 3
    topology = Topology.preset("ring", ranks, capacity=width)

    def wave(chunk, start):
        return tuple(
            Transfer(
                Slot(rank, start + chunk),
                Slot((rank + 1) % ranks, start + width + chunk),
            )
            for rank in range(ranks)
        )

    first = tuple(wave(chunk, 0) for chunk in range(width))
    second = tuple(wave(chunk, width) for chunk in range(width))
    if forward_together:
        second = (tuple(transfer for round_ in second for transfer in round_),)
    outputs = tuple(
        tuple(
            ((rank - origin) % ranks) * width + index
            for origin in range(ranks)
            for index in range(width)
        )
        for rank in range(ranks)
    )
    return Plan(topology, Request("allgather", width), first + second, outputs)


class CompactXMLTests(unittest.TestCase):
    def assert_replays_compact(self, plan, inputs, orders=None):
        document = export_commscheduler_xml(plan, compact=True)
        expected = tuple(
            tuple(_expected(plan, rank, offset) for offset in range(len(row)))
            for rank, row in enumerate(plan.outputs)
        )
        for order in orders or (None,):
            values, origins, sent, peak = _replay_compact(
                document, inputs, rank_order=order
            )
            self.assertEqual(
                values,
                tuple(replay_plan(plan, iteration).values for iteration in inputs),
            )
            self.assertEqual(origins, (expected,) * len(inputs))
            self.assertTrue(all(amount <= 2 for amount in peak.values()))
        return XML.fromstring(document), sent

    def test_authored_ring_fuses_real_transfer_and_reduction_chains(self):
        plan = _ring_program()
        baseline = XML.fromstring(export_commscheduler_xml(plan))
        inputs = tuple(
            tuple(tuple(x + 100 * i for x in row) for row in _RING_INPUTS)
            for i in range(4)
        ) + (((1e16, 1e-16, -5.0), (-1e16, 2.0, 1e16), (1.25, -2.0, -1e16)),)
        root, sent = self.assert_replays_compact(plan, inputs, permutations(range(3)))
        self.assertEqual(root.get("inplace"), "0")
        self.assertEqual(
            [gpu.get("s_chunks") for gpu in root.findall("gpu")], ["0", "0", "0"]
        )
        self.assertEqual(len(root.findall(".//tb")), 3)
        self.assertEqual(len(root.findall(".//step")), 15)
        self.assertLess(len(root.findall(".//tb")), len(baseline.findall(".//tb")))
        self.assertLess(len(root.findall(".//step")), len(baseline.findall(".//step")))
        self.assertEqual(
            [[step.get("type") for step in block] for block in root.findall(".//tb")],
            [["s", "rrs", "rrcs", "rcs", "r"]] * 3,
        )
        self.assertEqual(sent, {(0, 1): 20, (1, 2): 20, (2, 0): 20})

    def test_reduce_copy_finishes_without_sending_again(self):
        topology = Topology.preset("ring", 2)
        transfers = tuple(
            Transfer(Slot(rank, 0), Slot(1 - rank, 1)) for rank in range(2)
        )
        sums = tuple(
            Reduce((Slot(rank, 0), Slot(rank, 1)), Slot(rank, 2)) for rank in range(2)
        )
        plan = Plan(topology, Request("allreduce", 1), (transfers, sums), ((2,), (2,)))
        root, _ = self.assert_replays_compact(plan, (((11,), (-9,)),))
        self.assertEqual(len(root.findall(".//step[@type='rrc']")), 2)

    def test_fifo_credit_and_order_are_checked_before_fusion(self):
        within_credit = _early_send_allgather(1)
        root, _ = self.assert_replays_compact(within_credit, (((0,), (2,), (4,)),))
        self.assertEqual(len(root.findall(".//step[@type='rcs']")), 3)
        self.assertEqual(len(root.findall(".//step[@type='cpy']")), 3)
        # Two pending sends fill the peer window. Splitting the forward lets
        # every rank return a credit before waiting to send its received chunk.
        cases = (
            _early_send_allgather(2),
            _early_send_allgather(2, forward_together=False),
        )
        for plan in cases:
            with self.subTest(rounds=len(plan.rounds)):
                inputs = tuple(
                    tuple(range(rank * 10, rank * 10 + plan.request.chunks))
                    for rank in range(3)
                )
                following = tuple(tuple(value + 100 for value in row) for row in inputs)
                root, sent = self.assert_replays_compact(
                    plan, (inputs, following), permutations(range(3))
                )
                self.assertEqual(len(root.findall(".//tb")), 3)
                self.assertEqual(root.findall(".//step[@type='rcs']"), [])
                self.assertEqual(sent, {(0, 1): 8, (1, 2): 8, (2, 0): 8})

    def test_branching_and_multichannel_plans_keep_the_regular_lowering(self):
        topology = Topology.preset("complete", 3)
        request = CustomRequest(
            (1, 1, 1), (((Slot(0, 0),),), ((Slot(0, 0),),), ((Slot(0, 0),),))
        )
        branching = compile_plan(topology, request)
        constant = export_commscheduler_xml(branching)
        self.assertEqual(export_commscheduler_xml(branching, compact=True), constant)
        self.assertEqual(
            export_commscheduler_xml(_ring_program(), channels=2, compact=True),
            export_commscheduler_xml(_ring_program(), channels=2),
        )
        with self.assertRaisesRegex(ValueError, "compact must be a boolean"):
            export_commscheduler_xml(branching, compact=1)

    def test_observable_receive_keeps_its_unreduced_output(self):
        first, second, local = Slot(0, 0), Slot(0, 1), Slot(1, 0)
        received, summed = Slot(1, 2), Slot(1, 3)
        request = CustomRequest(
            (2, 2), (((first,), (second,)), ((first,), (first, local)))
        )
        plan = Plan(
            Topology.preset("ring", 2),
            request,
            ((Transfer(first, received),), (Reduce((received, local), summed),)),
            ((0, 1), (2, 3)),
        )
        default = export_commscheduler_xml(plan)
        self.assertEqual(export_commscheduler_xml(plan, compact=True), default)
        self.assertEqual(_replay(default, ((17, 2), (-4, 3)))[0], ((17, 2), (17, 13)))

    def test_compile_and_export_cli_expose_the_same_optional_lowering(self):
        compile_result = command(
            "compile",
            _PROGRAM,
            "--topology",
            _TOPOLOGY,
            "--format",
            "commscheduler-xml",
            "--compact",
        )
        self.assertEqual(compile_result.returncode, 0, compile_result.stderr)
        schedule = json.dumps(plan_document(_ring_program()))
        export_result = command(
            "export", "-", "--format", "commscheduler-xml", "--compact", stdin=schedule
        )
        self.assertEqual(export_result.returncode, 0, export_result.stderr)
        self.assertEqual(compile_result.stdout, export_result.stdout)
        self.assertIn('type="rrcs"', compile_result.stdout)
        rejected = command(
            "export", "-", "--format", "csv", "--compact", stdin=schedule
        )
        self.assertEqual(rejected.returncode, 2)
        self.assertIn("--compact require commscheduler-xml format", rejected.stderr)
        self.assertEqual(validate(_ring_program()).rounds, 6)
