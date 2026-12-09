import unittest
from collections import Counter
from dataclasses import replace
from importlib.util import find_spec
from itertools import product
from unittest.mock import patch

from commscheduler import (
    CapacityGroup,
    CustomRequest,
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
    read_commscheduler_xml,
    read_program,
    replay_plan,
    replay_runtime_program,
    validate,
)


def _critical_path_program():
    edges = ((0, 1), (0, 2))
    topology = Topology(
        3, tuple(Link(*edge) for edge in edges), (CapacityGroup("fabric", 1, edges),)
    )
    first, second = Slot(0, 0), Slot(1, 0)
    program = ScheduleProgram(
        CustomRequest((1, 1, 0), (((first,),), ((first, second),), ((first,),))),
        (TensorSpec("gradient", "float32", (4,)),),
        (InputValue("a", 0, "gradient", 0), InputValue("b", 1, "gradient", 0)),
        (
            Send("independent", "a", 2),
            Send("arrival", "a", 1),
            Sum("pair", ("arrival", "b")),
        ),
        (("a",), ("pair",), ("independent",)),
    )
    return topology, program


def _overlapping_groups_program():
    edges = ((0, 1), (0, 2), (0, 3), (0, 4))
    groups = (
        CapacityGroup("ab", 1, edges[:2]),
        CapacityGroup("bc", 1, edges[1:3]),
        CapacityGroup("cd", 1, edges[2:]),
    )
    topology = Topology(5, tuple(Link(*edge) for edge in edges), groups)
    program = ScheduleProgram(
        CustomRequest((1, 0, 0, 0, 0), (((Slot(0, 0),),),) * 5),
        (TensorSpec("input", "int32", ()),),
        (InputValue("a", 0, "input", 0),),
        (
            Send("first", "a", 1, round=0, deadline=1),
            Send("last", "a", 4, deadline=1),
            Send("second", "a", 2, deadline=1),
            Send("third", "a", 3, deadline=1),
        ),
        (("a",), ("first",), ("second",), ("third",), ("last",)),
    )
    return topology, program


def _contended_reductions_program():
    topology, distribution = _overlapping_groups_program()
    ranks = topology.ranks
    sends = tuple(
        replace(op, round=None, deadline=None) for op in distribution.operations
    )
    inputs = distribution.inputs + tuple(
        InputValue(f"local_{rank}", rank, "input", 0) for rank in range(1, ranks)
    )
    reductions = tuple(
        Sum(f"sum_{op.target}", (op.name, f"local_{op.target}")) for op in sends
    )
    origins = (((Slot(0, 0),),),) + tuple(
        ((Slot(0, 0), Slot(rank, 0)),) for rank in range(1, ranks)
    )
    outputs = (("a",),) + tuple((f"sum_{rank}",) for rank in range(1, ranks))
    return topology, replace(
        distribution,
        request=CustomRequest((1,) * ranks, origins),
        inputs=inputs,
        operations=sends + reductions,
        outputs=outputs,
    )


def _enumerate_assignments(topology, program, horizon):
    """Check every bounded assignment independently of the scheduler."""
    names = {value.name: value.rank for value in program.inputs}
    operations = {op.name: op for op in program.operations}
    names.update(
        (op.name, op.target) for op in operations.values() if isinstance(op, Send)
    )
    link_limits = {(link.source, link.target): link.capacity for link in topology.links}
    feasible = []
    for rounds in product(range(horizon), repeat=len(operations)):
        assigned = dict(zip(operations, rounds, strict=True))
        for name, op in operations.items():
            round_ = assigned[name]
            parents = (set(op.sources) & operations.keys()) | set(op.after)
            if (
                (op.round is not None and round_ != op.round)
                or (op.deadline is not None and round_ > op.deadline)
                or any(assigned[parent] >= round_ for parent in parents)
            ):
                break
        else:
            traffic = Counter(
                (assigned[op.name], (names[op.source], op.target))
                for op in operations.values()
                if isinstance(op, Send)
            )
            if any(count > link_limits[edge] for (_, edge), count in traffic.items()):
                continue
            if all(
                sum(traffic[round_, edge] for edge in group.links) <= group.capacity
                for round_ in range(horizon)
                for group in topology.capacity_groups
            ):
                feasible.append(assigned)
    return feasible


class ExactAuthoringOptionsTests(unittest.TestCase):
    def test_default_and_proof_arguments_remain_separate(self):
        topology, program = _critical_path_program()
        self.assertEqual(
            compile_program(topology, program, scheduling="greedy"),
            compile_program(topology, program),
        )
        for options, message in (
            ({"scheduling": "other"}, "unknown authored scheduling strategy"),
            ({"max_rounds": 3}, "require exact"),
            ({"timeout_ms": 20}, "require exact"),
            ({"scheduling": "exact", "max_rounds": -1}, "max_rounds must"),
            ({"scheduling": "exact", "max_rounds": False}, "max_rounds must"),
            ({"scheduling": "exact", "timeout_ms": True}, "timeout_ms must"),
            ({"scheduling": "exact", "timeout_ms": 0}, "timeout_ms must"),
        ):
            with (
                self.subTest(options=options),
                self.assertRaisesRegex(ValueError, message),
            ):
                compile_program(topology, program, **options)
        with self.assertRaisesRegex(ValueError, "requires z3-solver"):
            with patch.dict("sys.modules", {"z3": None}):
                compile_program(topology, program, scheduling="exact")

    def test_deadline_fields_round_trip_and_validate(self):
        topology, program = _critical_path_program()
        bounded = replace(
            program,
            operations=(
                *program.operations[:2],
                replace(program.operations[2], deadline=2),
            ),
        )
        self.assertEqual(read_program(program_document(bounded)), bounded)
        self.assertEqual(len(compile_program(topology, bounded).rounds), 2)
        with self.assertRaisesRegex(ValueError, "fixed round exceeds"):
            Send("move", "a", 1, round=2, deadline=1)
        with self.assertRaisesRegex(ValueError, "operation deadline must"):
            Sum("sum", ("a", "b"), deadline=-1)
        with self.assertRaisesRegex(ValueError, "cannot precede its dependent rounds"):
            impossible = replace(
                program,
                operations=(
                    *program.operations[:2],
                    replace(program.operations[2], deadline=0),
                ),
            )
            compile_program(topology, impossible, scheduling="exact")

    def test_zero_round_proof_and_limits_do_not_require_returning_a_feasible_guess(
        self,
    ):
        topology, program = _critical_path_program()
        local = ScheduleProgram(
            Request("allgather", 1), program.tensors, program.inputs[:1], (), (("a",),)
        )
        self.assertEqual(
            compile_program(
                Topology(1, ()), local, scheduling="exact", max_rounds=0
            ).rounds,
            (),
        )
        with self.assertRaisesRegex(ValueError, "require at least 2"):
            compile_program(topology, program, scheduling="exact", max_rounds=1)
        with patch("commscheduler.authoring_exact._MAX_MODEL_TERMS", 1):
            with self.assertRaisesRegex(ValueError, "minimum remains unproved"):
                compile_program(topology, program, scheduling="exact")
        with patch("commscheduler.authoring_exact.monotonic_ns", side_effect=(0, 1_000_001)):
            with self.assertRaisesRegex(
                ValueError, "timed out before establishing a minimum"
            ):
                compile_program(topology, program, scheduling="exact", timeout_ms=1)


@unittest.skipUnless(find_spec("z3"), "z3-solver is an optional dependency")
class ExactAuthoringProofTests(unittest.TestCase):
    def test_exact_placement_improves_greedy_round_count_and_preserves_xml_result(self):
        topology, program = _contended_reductions_program()
        self.assertFalse(_enumerate_assignments(topology, program, 2))
        self.assertEqual(len(_enumerate_assignments(topology, program, 3)), 8)
        with self.assertRaisesRegex(ValueError, "unsatisfiable"):
            compile_program(topology, program, scheduling="exact", max_rounds=2)
        heuristic = compile_program(topology, program)
        exact = compile_program(topology, program, scheduling="exact", max_rounds=3)
        self.assertEqual((len(heuristic.rounds), len(exact.rounds)), (4, 3))
        self.assertEqual(exact, compile_program(topology, program, scheduling="exact"))
        self.assertEqual(
            validate(exact).capacity_group_peaks, (("ab", 1), ("bc", 1), ("cd", 1))
        )
        inputs = ((3,), (7,), (11,), (13,), (17,))
        values = ((3,), (10,), (14,), (16,), (20,))
        self.assertEqual(replay_plan(exact, inputs).values, values)
        for plan in (heuristic, exact):
            xml = read_commscheduler_xml(export_commscheduler_xml(plan))
            result = replay_runtime_program(xml, inputs, request=program.request)
            self.assertEqual(result.values, values)
            self.assertEqual(result.origins, program.request.output_sources)

    def test_exact_placement_meets_pins_where_greedy_exhausts_the_deadline(self):
        topology, program = _overlapping_groups_program()
        self.assertEqual(_enumerate_assignments(topology, program, 1), [])
        self.assertEqual(
            _enumerate_assignments(topology, program, 2),
            [
                {"first": 0, "last": 1, "second": 1, "third": 0},
            ],
        )
        with self.assertRaisesRegex(ValueError, "cannot fit.*round 1"):
            compile_program(topology, program)
        exact = compile_program(topology, program, scheduling="exact")
        self.assertEqual(
            tuple(tuple(op.target.rank for op in round_) for round_ in exact.rounds),
            ((1, 3), (4, 2)),
        )
        self.assertEqual(
            replay_plan(exact, ((13,), (), (), (), ())).values, ((13,),) * 5
        )

        conflict = replace(
            program,
            operations=(
                program.operations[0],
                replace(program.operations[1], round=0),
                *program.operations[2:],
            ),
        )
        self.assertFalse(_enumerate_assignments(topology, conflict, 2))
        with self.assertRaisesRegex(ValueError, "unsatisfiable"):
            compile_program(topology, conflict, scheduling="exact")

    def test_capacity_above_one_and_distant_pins_preserve_empty_rounds(self):
        topology, program = _overlapping_groups_program()
        topology = replace(
            topology,
            capacity_groups=(CapacityGroup("fabric", 2, ((0, 1), (0, 2), (0, 3))),),
        )
        far = replace(
            program,
            operations=tuple(
                replace(
                    op,
                    round=7 if op.name == "last" else None,
                    deadline=None if op.name == "last" else 1,
                )
                for op in program.operations
            ),
        )
        plan = compile_program(topology, far, scheduling="exact", max_rounds=8)
        self.assertEqual(len(plan.rounds), 8)
        self.assertEqual(tuple(op.target.rank for op in plan.rounds[7]), (4,))
        self.assertTrue(any(not round_ for round_ in plan.rounds))
        self.assertEqual(dict(validate(plan).capacity_group_peaks), {"fabric": 2})

        overload = replace(
            far,
            operations=tuple(
                replace(op, round=0) if op.name != "last" else op
                for op in far.operations
            ),
        )
        with self.assertRaisesRegex(ValueError, "unsatisfiable"):
            compile_program(topology, overload, scheduling="exact", max_rounds=8)

    def test_solver_unknown_and_invalid_witness_do_not_yield_a_plan(self):
        import z3

        class UnfinishedSolver:
            def set(self, **options):
                pass

            def add(self, *constraints):
                pass

            def check(self, *assumptions):
                return z3.unknown

            def reason_unknown(self):
                return "test solver interrupt"

        topology, program = _critical_path_program()
        with patch.object(z3, "Solver", return_value=UnfinishedSolver()):
            with self.assertRaisesRegex(
                ValueError, "test solver interrupt.*minimum remains unproved"
            ):
                compile_program(topology, program, scheduling="exact")
        with patch(
            "commscheduler.authoring._exact_positions",
            return_value=(2, {"independent": 0, "arrival": 1, "pair": 0}),
        ):
            with self.assertRaisesRegex(RuntimeError, "violated timing"):
                compile_program(topology, program, scheduling="exact")
        with patch(
            "commscheduler.authoring._exact_positions",
            return_value=(2, {"independent": 1, "arrival": 0}),
        ):
            with self.assertRaisesRegex(RuntimeError, "omitted authored operations"):
                compile_program(topology, program, scheduling="exact")
        with patch(
            "commscheduler.authoring._exact_positions",
            return_value=(3, {"independent": 1, "arrival": 0, "pair": 1}),
        ):
            with self.assertRaisesRegex(
                RuntimeError, "shorter than the proved minimum"
            ):
                compile_program(topology, program, scheduling="exact")
