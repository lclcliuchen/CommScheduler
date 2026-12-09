import json
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as XML

from test_cli import command
from test_runtime_xml import _replay

from commscheduler import (
    CapacityGroup,
    CustomRequest,
    DType,
    InputValue,
    Link,
    Request,
    ScheduleProgram,
    Send,
    Slot,
    Sum,
    TensorSpec,
    Topology,
    compile_program,
    export_commscheduler_xml,
    program_document,
    read_program,
    replay_plan,
    validate,
)
from commscheduler.io import read_plan, read_topology

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
_RING_PROGRAM = _EXAMPLES / "ring-program.json"
_RING_TOPOLOGY = _EXAMPLES / "ring-shared-topology.json"
_INPUTS = ((2, 13, 41), (3, 17, 43), (5, 19, 47))


def _ring():
    return (
        read_topology(json.loads(_RING_TOPOLOGY.read_text())),
        read_program(json.loads(_RING_PROGRAM.read_text())),
    )


def _copy_program():
    tensor = TensorSpec("x", "float32", ())
    return ScheduleProgram(
        CustomRequest((1, 1), ((), ((Slot(0, 0),),))),
        (tensor,),
        (InputValue("a", 0, "x", 0), InputValue("b", 1, "x", 0)),
        (Send("copied", "a", 1),),
        ((), ("copied",)),
    )


def _shared_capacity_program():
    edges = ((0, 2), (1, 2))
    topology = Topology(
        3, tuple(Link(*edge) for edge in edges), (CapacityGroup("fabric", 1, edges),)
    )
    program = ScheduleProgram(
        CustomRequest((2, 2, 0), ((), (), ((Slot(0, 0),), (Slot(1, 1),)))),
        (TensorSpec("x", "float64", (2,), 2),),
        (
            InputValue("p", 0, "x", 0),
            InputValue("q", 0, "x", 1),
            InputValue("r", 1, "x", 0),
            InputValue("s", 1, "x", 1),
        ),
        (
            Send("p_to_2", "p", 2),
            Send("q_to_2", "q", 2),
            Send("s_to_2", "s", 2, after=("r_to_2",), round=1),
            Send("r_to_2", "r", 2),
        ),
        ((), (), ("p_to_2", "s_to_2")),
    )
    return topology, program


class AuthoredProgramTests(unittest.TestCase):
    def test_authored_ring_matches_numerical_and_provenance_oracles(self):
        topology, program = _ring()
        self.assertEqual(read_program(program_document(program)), program)
        self.assertEqual(program.tensors[0].chunk_elements, 4)
        self.assertIs(program.tensors[0].dtype, DType.FLOAT32)

        plan = compile_program(topology, program)
        stats = validate(plan)
        self.assertEqual(
            (stats.rounds, stats.transfers, stats.reductions, stats.peak_link_load),
            (6, 12, 6, 1),
        )
        self.assertEqual(stats.capacity_group_peaks, (("shared-fabric", 2),))
        self.assertEqual(replay_plan(plan, _INPUTS).values, ((10, 49, 131),) * 3)
        values, origins = _replay(export_commscheduler_xml(plan), _INPUTS)
        self.assertEqual(values, ((10, 49, 131),) * 3)
        self.assertEqual(
            origins,
            (
                tuple(
                    Counter(Slot(rank, chunk) for rank in range(3))
                    for chunk in range(3)
                ),
            )
            * 3,
        )

        reversed_ops = replace(program, operations=program.operations[::-1])
        self.assertEqual(
            replay_plan(compile_program(topology, reversed_ops), _INPUTS).values, values
        )
        stricter = replace(
            topology,
            capacity_groups=(replace(topology.capacity_groups[0], capacity=1),),
        )
        with self.assertRaisesRegex(ValueError, "fixed round 0 exceeds capacity"):
            compile_program(stricter, program)

    def test_deadlines_reserve_shared_capacity_for_forward_dependencies(self):
        topology, program = _shared_capacity_program()
        self.assertEqual(read_program(program_document(program)), program)
        plan = compile_program(topology, program)
        self.assertEqual(compile_program(topology, program), plan)
        self.assertEqual(
            tuple(ops[0].source for ops in plan.rounds),
            (Slot(1, 0), Slot(1, 1), Slot(0, 0), Slot(0, 1)),
        )
        self.assertEqual(validate(plan).capacity_group_peaks, (("fabric", 1),))
        self.assertEqual(
            replay_plan(plan, ((2, 3), (5, 7), ())).values, ((), (), (2, 7))
        )

        impossible = replace(
            program,
            operations=(
                program.operations[0],
                program.operations[1],
                replace(program.operations[2], after=("r_to_2", "p_to_2")),
                program.operations[3],
            ),
        )
        with self.assertRaisesRegex(ValueError, "capacity by round 0"):
            compile_program(topology, impossible)

        # A control dependency also needs a full round when both sends
        # read initial values.
        bad_timing = replace(
            program,
            operations=(
                program.operations[0],
                program.operations[1],
                program.operations[2],
                replace(program.operations[3], round=1),
            ),
        )
        with self.assertRaisesRegex(ValueError, "cannot precede its dependent rounds"):
            compile_program(topology, bad_timing)

    def test_empty_output_rows_and_explicit_idle_rounds(self):
        topology = Topology.preset("line", 2)
        program = _copy_program()
        delayed = replace(
            program, operations=(replace(program.operations[0], round=2),)
        )
        plan = compile_program(topology, delayed)
        self.assertEqual(plan.rounds[:2], ((), ()))
        self.assertEqual(replay_plan(plan, ((14,), (9,))).values, ((), (14,)))

        local = ScheduleProgram(
            Request("allgather", 1),
            program.tensors,
            program.inputs[:1],
            (),
            (("a",),),
        )
        self.assertEqual(compile_program(Topology.preset("ring", 1), local).rounds, ())

    def test_graph_reports_malformed_and_cyclic_references(self):
        topology = Topology.preset("line", 2)
        program = _copy_program()
        cases = (
            ((Send("copied", "unknown", 1),), "reads unknown value"),
            ((Send("copied", "a", 1, after=("b",)),), "depends on unknown operation"),
            (
                (Send("copied", "again", 1), Send("again", "copied", 0)),
                "dependency cycle",
            ),
            ((Send("copied", "a", 1), Send("copied", "b", 0)), "names must be unique"),
            ((Send("a", "b", 0),), "distinct value names"),
            ((Send("copied", "a", 0),), "missing directed link"),
        )
        for operations, diagnostic in cases:
            with (
                self.subTest(diagnostic=diagnostic),
                self.assertRaisesRegex(ValueError, diagnostic),
            ):
                compile_program(topology, replace(program, operations=operations))

        with self.assertRaisesRegex(ValueError, "requires a Topology"):
            compile_program(None, program)

    def test_validates_tensor_inputs_and_collective_output_bindings(self):
        topology = Topology.preset("line", 2)
        program = _copy_program()
        cases = (
            (
                replace(
                    program,
                    inputs=(replace(program.inputs[0], chunk=1), program.inputs[1]),
                ),
                "unknown tensor chunk",
            ),
            (
                replace(
                    program,
                    inputs=(replace(program.inputs[0], rank=2), program.inputs[1]),
                ),
                "outside the topology",
            ),
            (replace(program, inputs=program.inputs[:1]), "input count for rank 1"),
            (
                replace(
                    program,
                    tensors=program.tensors + (TensorSpec("y", "float64", ()),),
                    inputs=(program.inputs[0], replace(program.inputs[1], tensor="y")),
                ),
                "share a scalar dtype and element count",
            ),
            (replace(program, outputs=((),)), "requires 2 output rows"),
            (replace(program, outputs=((), ("unknown",))), "unknown value"),
            (replace(program, outputs=((), ("a",))), "cannot output"),
            (replace(program, outputs=((), ())), "do not match the collective shape"),
            (replace(program, outputs=((), ("b",))), "incorrect collective provenance"),
        )
        for candidate, diagnostic in cases:
            with (
                self.subTest(diagnostic=diagnostic),
                self.assertRaisesRegex(ValueError, diagnostic),
            ):
                compile_program(topology, candidate)

    def test_sums_require_local_distinct_contributions_to_one_logical_chunk(self):
        topology = Topology.preset("line", 2)
        program = _copy_program()
        copy = program.operations[0]
        cases = (
            (replace(program, operations=(copy, Sum("bad", ("a", "b")))), "same rank"),
            (
                replace(
                    program,
                    operations=(
                        copy,
                        Send("second", "a", 1),
                        Sum("bad", ("copied", "second")),
                    ),
                ),
                "repeats an original input contribution",
            ),
            (
                replace(
                    program,
                    tensors=program.tensors + (TensorSpec("y", "float32", ()),),
                    inputs=(program.inputs[0], replace(program.inputs[1], tensor="y")),
                    operations=(copy, Sum("bad", ("copied", "b"))),
                ),
                "mixes logical tensor chunks",
            ),
        )
        for candidate, diagnostic in cases:
            with (
                self.subTest(diagnostic=diagnostic),
                self.assertRaisesRegex(ValueError, diagnostic),
            ):
                compile_program(topology, candidate)

    def test_rejects_malformed_program_records(self):
        valid = program_document(_copy_program())
        for fields, diagnostic in (
            ({"format": "commscheduler.program/v1"}, "expected program format"),
            (
                {"operations": [{"kind": "multiply", "name": "m"}]},
                "unknown authored operation",
            ),
            (
                {
                    "operations": [
                        {
                            "kind": "send",
                            "name": "m",
                            "source": "a",
                            "target": 1,
                            "sources": [],
                        }
                    ]
                },
                "invalid send fields",
            ),
            ({"outputs": "copied"}, "outputs must be an array"),
        ):
            with (
                self.subTest(diagnostic=diagnostic),
                self.assertRaisesRegex(ValueError, diagnostic),
            ):
                read_program(valid | fields)

        malformed = (
            (TensorSpec, ("", "float32", ()), "tensor name"),
            (TensorSpec, ("x", "unknown", ()), "unsupported tensor dtype"),
            (TensorSpec, ("x", "float32", 3), "tuple or list"),
            (TensorSpec, ("x", "float32", (0,)), "tensor dimension"),
            (TensorSpec, ("x", "float32", (3,), 2), "divisible"),
            (Send, ("x", "a", 1, ("s", "s")), "repeats a prerequisite"),
            (Send, ("x", "a", 1, (), -1), "operation round"),
            (Send, ("x", "a", 1, (), 100_000), "less than"),
            (Sum, ("x", ("a", "a")), "distinct source names"),
            (ScheduleProgram, (None, (), (), (), ()), "requires a collective request"),
            (
                ScheduleProgram,
                (Request("allgather", 1), (1,), (), (), ()),
                "invalid program tensors",
            ),
        )
        for factory, args, diagnostic in malformed:
            with (
                self.subTest(diagnostic=diagnostic),
                self.assertRaisesRegex(ValueError, diagnostic),
            ):
                factory(*args)

    def test_compile_cli_writes_verified_schedule_and_runtime_xml(self):
        schedule = command(
            "compile",
            "-",
            "--topology",
            _RING_TOPOLOGY,
            stdin=_RING_PROGRAM.read_text(),
        )
        self.assertEqual(schedule.returncode, 0, schedule.stderr)
        self.assertEqual(
            replay_plan(read_plan(json.loads(schedule.stdout)), _INPUTS).values,
            ((10, 49, 131),) * 3,
        )
        xml = command(
            "compile",
            _RING_PROGRAM,
            "--topology",
            _RING_TOPOLOGY,
            "--format",
            "commscheduler-xml",
            "--channels",
            2,
            "--max-bytes",
            65536,
        )
        self.assertEqual(xml.returncode, 0, xml.stderr)
        self.assertEqual(XML.fromstring(xml.stdout).attrib["maxBytes"], "65536")
        self.assertEqual(_replay(xml.stdout, _INPUTS)[0], ((10, 49, 131),) * 3)

        dual_stdin = command("compile", "-", "--topology", "-", stdin="{}")
        self.assertEqual(dual_stdin.returncode, 2)
        self.assertIn("only one input document", dual_stdin.stderr)

        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "schedule.json"
            output.write_text("existing schedule")
            invalid = command(
                "compile", "-", "--topology", _RING_TOPOLOGY, "-o", output, stdin="{}"
            )
            self.assertEqual(invalid.returncode, 2)
            self.assertIn("invalid program fields", invalid.stderr)
            self.assertEqual(output.read_text(), "existing schedule")
