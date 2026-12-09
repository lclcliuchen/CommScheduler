import json
import subprocess
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as XML


def command(*args, stdin=None):
    return subprocess.run(
        [sys.executable, "-m", "commscheduler", *map(str, args)],
        cwd=Path(__file__).resolve().parents[1],
        input=stdin,
        text=True,
        capture_output=True,
        check=False,
        timeout=10,
    )


class CLITests(unittest.TestCase):
    def assert_success(self, completed):
        self.assertEqual(completed.returncode, 0, completed.stderr)
        return completed.stdout

    def test_cli_checks_a_hierarchical_alltoall(self):
        result = self.assert_success(
            command(
                "plan-hierarchical",
                "alltoall",
                "--chunks",
                2,
                "--topology",
                "examples/hierarchy-directed-topology.json",
                "--hierarchy",
                "examples/hierarchy-two-groups.json",
                "--fallback",
                "error",
            )
        )
        original = [[100 * rank + item for item in range(8)] for rank in range(4)]
        expected = [
            [value for sender in original for value in sender[2 * rank : 2 * rank + 2]]
            for rank in range(4)
        ]
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "inputs.json"
            path.write_text(json.dumps(original), encoding="utf-8")
            actual = self.assert_success(
                command("replay", "-", "--inputs", path, stdin=result)
            )
        self.assertEqual(json.loads(actual)["values"], expected)

    def test_standalone_replay_commands_report_values_and_contributors(self):
        inputs = "[[2], [3]]"
        topology = self.assert_success(command("topology", "line", "--ranks", 2))
        schedule = self.assert_success(
            command("plan", "gather", "--root", 1, "--topology", "-", stdin=topology)
        )
        detail = json.loads(
            self.assert_success(
                command("check", "-", "--capacity-report", stdin=schedule)
            )
        )
        usage = detail.pop("capacity")
        self.assertEqual(
            detail,
            json.loads(self.assert_success(command("check", "-", stdin=schedule))),
        )
        self.assertEqual(usage["groups"], {})
        self.assertEqual(usage["links"][0]["saturated_rounds"], 1)
        self.assertEqual(usage["links"][1]["transfers"], 0)
        artifact = self.assert_success(command("export-padded", "-", stdin=schedule))
        with TemporaryDirectory() as temporary:
            padded = Path(temporary) / "padded.json"
            padded.write_text(artifact, encoding="utf-8")
            cases = (
                ("xml", ("examples/runtime-catalog/basic.xml", "--inputs", "-")),
                (
                    "message",
                    (
                        "allreduce",
                        "--xml",
                        "examples/runtime-catalog/basic.xml",
                        "--ranks",
                        2,
                        "--count",
                        1,
                        "--element-bytes",
                        4,
                        "--inputs",
                        "-",
                    ),
                ),
                ("padded", (padded, "--inputs", "-")),
            )
            for method, arguments in cases:
                with self.subTest(method=method):
                    replay = json.loads(
                        self.assert_success(
                            command(f"replay-{method}", *arguments, stdin=inputs)
                        )
                    )
                    sources = [{"rank": rank, "index": 0} for rank in (0, 1)]
                    if method == "padded":
                        self.assertEqual(replay["values"], [[], [2, 3]])
                        self.assertEqual(
                            replay["origins"], [[], [[sources[0]], [sources[1]]]]
                        )
                    else:
                        self.assertEqual(replay["values"], [[5], [5]])
                        self.assertEqual(replay["origins"], [[sources], [sources]])

    def test_cli_explains_loop_alignment_and_catalog_misses(self):
        arguments = (
            "select-runtime",
            "examples/runtime-catalog/catalog.json",
            "allreduce",
            "--ranks",
            2,
            "--element-bytes",
            4,
            "--count",
        )
        aligned = json.loads(self.assert_success(command(*arguments, 8)))
        self.assertEqual(aligned["selected"]["id"], "wide")
        fallback = json.loads(self.assert_success(command(*arguments, 9)))
        self.assertEqual(fallback["message_bytes"], 36)
        self.assertEqual(fallback["selected"]["id"], "basic")
        self.assertIn("loop chunks", fallback["matches"][0]["reasons"][0])
        miss = json.loads(self.assert_success(command(*arguments, 16)))
        self.assertIsNone(miss["selected"])
        error = command(*arguments, 9, "--spec", "-", "--topology", "-")
        self.assertIn("only one input document", error.stderr)

    def test_cli_replays_message_catalog_and_xml_with_scalar_origins(self):
        arguments = (
            "replay-message",
            "allreduce",
            "--ranks",
            2,
            "--count",
            8,
            "--element-bytes",
            4,
            "--inputs",
            "-",
        )
        inputs = json.dumps([list(range(1, 9)), list(range(8, 0, -1))])
        catalog = json.loads(
            self.assert_success(
                command(
                    *arguments,
                    "--catalog",
                    "examples/runtime-catalog/catalog.json",
                    stdin=inputs,
                )
            )
        )
        direct = json.loads(
            self.assert_success(
                command(
                    *arguments,
                    "--xml",
                    "examples/runtime-catalog/wide.xml",
                    stdin=inputs,
                )
            )
        )
        self.assertEqual(catalog["catalog_id"], "wide")
        self.assertIsNone(direct["catalog_id"])
        self.assertEqual(direct["values"], [[9] * 8] * 2)
        self.assertEqual(catalog["origins"], direct["origins"])
        self.assertEqual(
            direct["origins"][1][7], [{"rank": 0, "index": 7}, {"rank": 1, "index": 7}]
        )
        self.assertIn(
            "only one input document", command(*arguments, "--xml", "-").stderr
        )

    @unittest.skipUnless(find_spec("z3"), "z3-solver is an optional dependency")
    def test_cli_returns_complete_validated_frontier(self):
        result = json.loads(
            self.assert_success(
                command(
                    "frontier",
                    "--topology",
                    "examples/pareto-topology.json",
                    "--spec",
                    "examples/pareto-collective.json",
                    "--max-rounds",
                    5,
                    "--timeout-ms",
                    10000,
                )
            )
        )
        self.assertTrue(result["complete"])
        self.assertEqual(result["proven_through"], 5)
        self.assertEqual(
            [(p["rounds"], p["transfers"]) for p in result["points"]], [(2, 4), (3, 3)]
        )
        for point in result["points"]:
            with self.subTest(rounds=point["rounds"]):
                report = self.assert_success(
                    command("check", "-", stdin=json.dumps(point["plan"]))
                )
                self.assertEqual(json.loads(report)["transfers"], point["transfers"])

    def test_compose_connects_reduce_scatter_and_allgather(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            topology = root / "topology.json"
            self.assert_success(
                command("topology", "complete", "--ranks", 2, "-o", topology)
            )
            first, second = root / "scatter.json", root / "gather.json"
            self.assert_success(
                command(
                    "plan",
                    "reduce-scatter",
                    "--chunks",
                    2,
                    "--topology",
                    topology,
                    "-o",
                    first,
                )
            )
            self.assert_success(
                command(
                    "plan",
                    "allgather",
                    "--chunks",
                    2,
                    "--topology",
                    topology,
                    "-o",
                    second,
                )
            )
            composed = root / "allreduce.json"
            self.assert_success(command("compose", first, second, "-o", composed))
            expected = [[16, 27, 42, 56]] * 2
            result = command(
                "replay", composed, "--inputs", "-", stdin="[[1,2,3,4],[15,25,39,52]]"
            )
            self.assertEqual(
                json.loads(self.assert_success(result))["values"], expected
            )
            self.assertIn(
                "only one input document", command("compose", "-", "-").stderr
            )

    def test_expands_and_replays_a_runtime_program(self):
        with TemporaryDirectory() as temporary:
            work = Path(temporary)
            topology = self.assert_success(
                command("topology", "complete", "--ranks", 2)
            )
            plan = self.assert_success(
                command(
                    "plan",
                    "allreduce",
                    "--chunks",
                    2,
                    "--topology",
                    "-",
                    stdin=topology,
                )
            )
            schedule = work / "expanded.json"
            self.assert_success(
                command(
                    "expand",
                    "-",
                    "--instances",
                    3,
                    "--layout",
                    "interleaved",
                    "-o",
                    schedule,
                    stdin=plan,
                )
            )
            program = self.assert_success(
                command("export", schedule, "--format", "commscheduler-xml")
            )
            stats = json.loads(
                self.assert_success(command("check-xml", "-", stdin=program))
            )
            self.assertEqual(stats["input_chunks"], [6, 6])
            self.assertEqual(stats["output_chunks"], [6, 6])
            inputs = work / "inputs.json"
            inputs.write_text(json.dumps([list(range(1, 7)), list(range(10, 70, 10))]))
            result = json.loads(
                self.assert_success(
                    command("replay-xml", "-", "--inputs", inputs, stdin=program)
                )
            )
            self.assertEqual(result["values"], [list(range(11, 77, 11))] * 2)
            self.assertEqual(
                result["origins"][1][5],
                [
                    {"rank": 0, "index": 5},
                    {"rank": 1, "index": 5},
                ],
            )
            rejected = command("replay-xml", "-", "--inputs", "-", stdin=program)
            self.assertIn("only one input document", rejected.stderr)
            self.assertNotEqual(rejected.returncode, 0)

    def test_full_workflow_from_stdin_to_json_csv_and_dot(self):
        with TemporaryDirectory() as temporary:
            work = Path(temporary)
            topology = self.assert_success(command("topology", "ring", "--ranks", 3))
            self.assertEqual(json.loads(topology)["format"], "commscheduler.topology/v2")
            schedule = work / "schedule.json"
            self.assert_success(
                command(
                    "plan",
                    "allreduce",
                    "--topology",
                    "-",
                    "--chunks",
                    2,
                    "-o",
                    schedule,
                    stdin=topology,
                )
            )
            self.assertEqual(
                json.loads(schedule.read_text())["format"], "commscheduler.schedule/v2"
            )

            stats = json.loads(self.assert_success(command("check", schedule)))
            self.assertEqual(stats["ranks"], 3)
            self.assertGreater(stats["reductions"], 0)
            result = self.assert_success(
                command(
                    "replay",
                    schedule,
                    "--inputs",
                    "-",
                    stdin="[[1, 10], [2, 20], [3, 30]]",
                )
            )
            self.assertEqual(json.loads(result)["values"], [[6, 60]] * 3)
            csv_text = self.assert_success(
                command("export", schedule, "--format", "csv")
            )
            self.assertIn("round,kind,sources,target_rank,target_slot", csv_text)
            dot_text = self.assert_success(
                command("export", schedule, "--format", "dot")
            )
            self.assertIn("r0 -> r1", dot_text)

    def test_rejected_input_does_not_replace_existing_output(self):
        with TemporaryDirectory() as temporary:
            schedule = Path(temporary) / "schedule.json"
            schedule.write_text("earlier output")
            result = command(
                "plan",
                "allgather",
                "--topology",
                "-",
                "-o",
                schedule,
                stdin='{"ranks": 2}',
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("invalid topology fields", result.stderr)
            self.assertEqual(schedule.read_text(), "earlier output")

    def test_shared_capacity_is_carried_into_the_schedule_and_report(self):
        topology = {
            "format": "commscheduler.topology/v2",
            "ranks": 2,
            "links": [{"source": 0, "target": 1}, {"source": 1, "target": 0}],
            "capacity_groups": [
                {"name": "half-duplex", "capacity": 1, "links": [[0, 1], [1, 0]]}
            ],
        }
        schedule = self.assert_success(
            command("plan", "allgather", "--topology", "-", stdin=json.dumps(topology))
        )
        report = json.loads(self.assert_success(command("check", "-", stdin=schedule)))
        self.assertEqual(report["rounds"], 2)
        self.assertEqual(report["capacity_group_peaks"], {"half-duplex": 1})

    def test_route_comparison_flag_selects_a_faster_verified_plan(self):
        topology = {
            "format": "commscheduler.topology/v2",
            "ranks": 3,
            "links": [
                {"source": 0, "target": 1, "capacity": 4, "cost": 2},
                {"source": 1, "target": 2, "capacity": 4, "cost": 2},
                {"source": 0, "target": 2},
            ],
        }
        schedule = self.assert_success(
            command(
                "plan",
                "broadcast",
                "--root",
                0,
                "--chunks",
                4,
                "--routing",
                "compare",
                "--topology",
                "-",
                stdin=json.dumps(topology),
            )
        )
        report = json.loads(self.assert_success(command("check", "-", stdin=schedule)))
        self.assertEqual(report["rounds"], 2)
        self.assertEqual(report["transfers"], 8)

    def test_only_one_input_may_use_standard_input(self):
        result = command("replay", "-", "--inputs", "-", stdin="[]")
        self.assertEqual(result.returncode, 2)
        self.assertIn("only one input document", result.stderr)

    def test_plan_custom_and_replay_asymmetric_outputs(self):
        spec = {
            "format": "commscheduler.collective/v2",
            "input_counts": [1, 1, 0],
            "output_sources": [[], [], [[[0, 0], [1, 0]], [[1, 0]]]],
        }
        with TemporaryDirectory() as temporary:
            work = Path(temporary)
            topology = work / "topology.json"
            self.assert_success(
                command("topology", "line", "--ranks", 3, "-o", topology)
            )
            schedule = work / "schedule.json"
            self.assert_success(
                command(
                    "plan-custom",
                    "-",
                    "--topology",
                    topology,
                    "--routing",
                    "compare",
                    "-o",
                    schedule,
                    stdin=json.dumps(spec),
                )
            )
            self.assertEqual(
                json.loads(schedule.read_text())["request"],
                {"collective": "custom", "spec": spec},
            )
            report = json.loads(self.assert_success(command("check", schedule)))
            self.assertEqual((report["transfers"], report["reductions"]), (3, 1))
            actual = self.assert_success(
                command("replay", schedule, "--inputs", "-", stdin="[[4], [6], []]")
            )
            self.assertEqual(json.loads(actual)["values"], [[], [], [10, 6]])

    def test_plan_custom_rejects_two_inputs_on_standard_input(self):
        result = command("plan-custom", "-", "--topology", "-", stdin="{}")
        self.assertEqual(result.returncode, 2)
        self.assertIn("only one input document", result.stderr)

    @unittest.skipUnless(find_spec("z3"), "z3-solver is an optional dependency")
    def test_exact_cli_verifies_plan_and_preserves_output_on_infeasible_bound(self):
        topology = self.assert_success(command("topology", "line", "--ranks", 3))
        with TemporaryDirectory() as temporary:
            schedule = Path(temporary) / "schedule.json"
            arguments = (
                "plan",
                "broadcast",
                "--root",
                0,
                "--routing",
                "exact",
                "--topology",
                "-",
                "-o",
                schedule,
            )
            self.assert_success(command(*arguments, "--max-rounds", 2, stdin=topology))
            saved = schedule.read_bytes()
            check = json.loads(self.assert_success(command("check", schedule)))
            self.assertEqual(check["rounds"], 2)

            rejected = command(*arguments, "--max-rounds", 1, stdin=topology)
            self.assertEqual(rejected.returncode, 2)
            self.assertIn("directed paths require at least 2", rejected.stderr)
            self.assertEqual(schedule.read_bytes(), saved)

    @unittest.skipUnless(find_spec("z3"), "z3-solver is an optional dependency")
    def test_exact_cli_plans_reduce_scatter_and_checks_its_sums(self):
        topology = self.assert_success(command("topology", "line", "--ranks", 3))
        with TemporaryDirectory() as temporary:
            schedule = Path(temporary) / "schedule.json"
            self.assert_success(
                command(
                    "plan",
                    "reduce-scatter",
                    "--routing",
                    "exact",
                    "--max-rounds",
                    3,
                    "--topology",
                    "-",
                    "-o",
                    schedule,
                    stdin=topology,
                )
            )
            stats = json.loads(self.assert_success(command("check", schedule)))
            result = self.assert_success(
                command(
                    "replay",
                    schedule,
                    "--inputs",
                    "-",
                    stdin="[[2, 13, 41], [3, 17, 43], [5, 19, 47]]",
                )
            )
            self.assertEqual(stats["rounds"], 3)
            self.assertEqual(json.loads(result)["values"], [[10], [49], [131]])

    def test_commscheduler_xml_cli_exports_and_preserves_previous_file_on_rejection(self):
        topology = self.assert_success(command("topology", "line", "--ranks", 2))
        schedule = self.assert_success(
            command("plan", "allgather", "--topology", "-", stdin=topology)
        )
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "allgather.xml"
            self.assert_success(
                command(
                    "export",
                    "-",
                    "--format",
                    "commscheduler-xml",
                    "--channels",
                    2,
                    "--max-bytes",
                    8192,
                    "-o",
                    output,
                    stdin=schedule,
                )
            )
            saved = output.read_text()
            header = XML.fromstring(saved)
            self.assertEqual(
                (header.attrib["coll"], header.attrib["maxBytes"]),
                ("allgather", "8192"),
            )

            broadcast = self.assert_success(
                command(
                    "plan", "broadcast", "--root", 0, "--topology", "-", stdin=topology
                )
            )
            rejected = command(
                "export", "-", "--format", "commscheduler-xml", "-o", output, stdin=broadcast
            )
            self.assertEqual(rejected.returncode, 2)
            self.assertIn("fixed root", rejected.stderr)
            self.assertEqual(output.read_text(), saved)

            invalid_option = command(
                "export", "-", "--format", "csv", "--channels", 2, stdin=schedule
            )
            self.assertEqual(invalid_option.returncode, 2)
            self.assertIn("require commscheduler-xml format", invalid_option.stderr)

    def test_named_scan_and_scratch_options_reach_the_runtime_export(self):
        topology = self.assert_success(command("topology", "complete", "--ranks", 3))
        schedule = self.assert_success(
            command("plan", "scan", "--topology", "-", stdin=topology)
        )
        with TemporaryDirectory() as temporary:
            plan = Path(temporary) / "scan.json"
            plan.write_text(schedule, encoding="utf-8")
            values = self.assert_success(
                command("replay", plan, "--inputs", "-", stdin="[[2],[3],[5]]")
            )
        self.assertEqual(json.loads(values)["values"], [[2], [5], [10]])
        xml = self.assert_success(
            command(
                "export",
                "-",
                "--format",
                "commscheduler-xml",
                "--reuse-scratch",
                "--max-scratch-slots",
                64,
                stdin=schedule,
            )
        )
        self.assertEqual(XML.fromstring(xml).attrib["coll"], "custom")
        mismatch = command(
            "export", "-", "--format", "csv", "--reuse-scratch", stdin=schedule
        )
        self.assertEqual(mismatch.returncode, 2)
        self.assertIn("require commscheduler-xml format", mismatch.stderr)
        unexpected_roots = command(
            "plan", "allgather", "--roots", 1, "--topology", "-", stdin=topology
        )
        self.assertEqual(unexpected_roots.returncode, 2)
        self.assertIn("--roots applies to multiroot", unexpected_roots.stderr)

    @unittest.skipUnless(find_spec("z3"), "exact scratch allocation requires z3-solver")
    def test_exact_scratch_export_enforces_a_proven_cap_before_writing(self):
        topology = self.assert_success(
            command("topology", "line", "--ranks", 4, "--capacity", 2)
        )
        schedule = self.assert_success(
            command(
                "plan",
                "reduce-scatter",
                "--chunks",
                3,
                "--topology",
                "-",
                stdin=topology,
            )
        )
        flags = (
            "export",
            "-",
            "--format",
            "commscheduler-xml",
            "--channels",
            2,
            "--exact-scratch",
            "--scratch-timeout-ms",
            2000,
        )
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "schedule.xml"
            self.assert_success(
                command(*flags, "--max-scratch-slots", 18, "-o", output, stdin=schedule)
            )
            saved = output.read_text(encoding="utf-8")
            self.assertEqual(
                [int(gpu.get("s_chunks")) for gpu in XML.fromstring(saved)],
                [3, 18, 17, 3],
            )
            failed = command(
                *flags, "--max-scratch-slots", 17, "-o", output, stdin=schedule
            )
            self.assertEqual(failed.returncode, 2)
            self.assertIn("rank 1", failed.stderr)
            self.assertIn("proven bound of 18", failed.stderr)
            self.assertEqual(output.read_text(encoding="utf-8"), saved)

        mismatch = command(
            "export", "-", "--format", "csv", "--exact-scratch", stdin=schedule
        )
        self.assertEqual(mismatch.returncode, 2)
        self.assertIn("require commscheduler-xml format", mismatch.stderr)
        deadline_only = command(
            "export",
            "-",
            "--format",
            "commscheduler-xml",
            "--scratch-timeout-ms",
            2000,
            stdin=schedule,
        )
        self.assertEqual(deadline_only.returncode, 2)
        self.assertIn("scratch_timeout_ms requires exact_scratch", deadline_only.stderr)

    def test_exact_scratch_compiles_the_zero_scratch_ring(self):
        xml = self.assert_success(
            command(
                "compile",
                "examples/ring-program.json",
                "--topology",
                "examples/ring-shared-topology.json",
                "--format",
                "commscheduler-xml",
                "--compact",
                "--exact-scratch",
                "--max-scratch-slots",
                0,
            )
        )
        self.assertEqual(
            [gpu.get("s_chunks") for gpu in XML.fromstring(xml)], ["0", "0", "0"]
        )

    def test_padded_cli_replays_asymmetric_logical_buffers(self):
        topology = self.assert_success(command("topology", "line", "--ranks", 3))
        schedule = self.assert_success(
            command("plan", "gather", "--root", 1, "--topology", "-", stdin=topology)
        )
        padded = json.loads(
            self.assert_success(command("export-padded", "-", stdin=schedule))
        )
        self.assertEqual(padded["layout"]["buffer_chunks"], 3)
        self.assertEqual(
            XML.fromstring(padded["program"]["text"]).attrib["coll"], "custom"
        )
        with TemporaryDirectory() as directory:
            artifact = Path(directory) / "padded.json"
            artifact.write_text(json.dumps(padded), encoding="utf-8")
            replay = json.loads(
                self.assert_success(
                    command(
                        "replay-padded",
                        artifact,
                        "--inputs",
                        "-",
                        "--elements-per-chunk",
                        2,
                        stdin="[[2, 11], [3, 13], [5, 17]]",
                    )
                )
            )
            self.assertEqual(replay["values"], [[], [2, 11, 3, 13, 5, 17], []])
            self.assertEqual(replay["origins"][1][3], [{"rank": 1, "index": 1}])
            padded["program"]["kind"] = "host"
            artifact.write_text(json.dumps(padded), encoding="utf-8")
            wrong_kind = command("replay-padded", artifact, "--inputs", "-", stdin="[]")
            self.assertEqual(wrong_kind.returncode, 2)
            self.assertIn("program kind does not match", wrong_kind.stderr)

    def test_topology_cli_transplants_only_with_a_verified_mapping(self):
        source = "examples/isomorphism-source-topology.json"
        target = "examples/isomorphism-target-topology.json"
        mapping = json.loads(
            self.assert_success(command("match-topology", source, target))
        )
        self.assertEqual(mapping["mapping"], [2, 0, 3, 1])
        incomplete = json.loads(
            self.assert_success(
                command("match-topology", source, target, "--max-states", 1)
            )
        )
        self.assertEqual(incomplete["status"], "incomplete")
        schedule = self.assert_success(
            command("plan", "allgather", "--topology", source)
        )
        transplanted = self.assert_success(
            command("transplant", "-", target, stdin=schedule)
        )
        expected = self.assert_success(
            command("transplant", "-", target, "--mapping", 2, 0, 3, 1, stdin=schedule)
        )
        self.assertEqual(transplanted, expected)
        invalid = command(
            "transplant", "-", target, "--mapping", 0, 1, 2, 3, stdin=schedule
        )
        self.assertEqual(invalid.returncode, 2)
        self.assertIn("does not preserve the target topology", invalid.stderr)

        with TemporaryDirectory() as directory:
            output = Path(directory) / "prior.json"
            output.write_text("previous verified plan", encoding="utf-8")
            halted = command(
                "transplant",
                "-",
                target,
                "--max-states",
                1,
                "-o",
                output,
                stdin=schedule,
            )
            self.assertEqual(halted.returncode, 2)
            self.assertIn("exhausted the state budget", halted.stderr)
            self.assertEqual(output.read_text(), "previous verified plan")

    def test_replan_cli_reports_preserved_work_and_keeps_previous_output_on_failure(
        self,
    ):
        source = "examples/replan-base-topology.json"
        target = "examples/replan-failed-topology.json"
        plan = self.assert_success(
            command(
                "plan", "broadcast", "--root", 0, "--chunks", 4, "--topology", source
            )
        )
        with TemporaryDirectory() as directory:
            output = Path(directory) / "repaired.json"
            self.assert_success(
                command("replan", "-", target, "-o", output, stdin=plan)
            )
            previous = output.read_bytes()
            detail = json.loads(
                self.assert_success(
                    command("replan", "-", target, "--details", stdin=plan)
                )
            )
            self.assertEqual(detail["plan"], json.loads(previous))
            self.assertEqual(detail["mode"], "repaired")
            self.assertEqual(detail["preserved_rounds"], 2)
            self.assertEqual(detail["first_conflict"]["reason"], "missing-link")
            self.assertEqual(detail["extra_transfers"], 4)
            replayed = self.assert_success(
                command(
                    "replay", output, "--inputs", "-", stdin="[[4,11,29,37],[],[],[]]"
                )
            )
            self.assertEqual(json.loads(replayed)["values"], [[4, 11, 29, 37]] * 4)
            failure = command(
                "replan",
                "-",
                target,
                "--max-extra-transfers",
                0,
                "-o",
                output,
                stdin=plan,
            )
            self.assertEqual(failure.returncode, 2)
            self.assertIn("transfer", failure.stderr)
            self.assertEqual(output.read_bytes(), previous)

    def test_padded_cli_uses_host_semantics_for_one_rank(self):
        topology = self.assert_success(command("topology", "line", "--ranks", 1))
        named = self.assert_success(
            command("plan", "scan", "--topology", "-", stdin=topology)
        )
        built_in = self.assert_success(
            command("plan", "allgather", "--topology", "-", stdin=topology)
        )
        unsupported = command("export-padded", "-", stdin=built_in)
        self.assertEqual(unsupported.returncode, 2)
        self.assertIn("requires a Plan with a CustomRequest", unsupported.stderr)

        exported = self.assert_success(command("export-padded", "-", stdin=named))
        self.assertEqual(json.loads(exported)["program"]["kind"], "host")
        with TemporaryDirectory() as directory:
            inputs = Path(directory) / "inputs.json"
            inputs.write_text("[[2, 11]]", encoding="utf-8")
            replayed = self.assert_success(
                command(
                    "replay-padded",
                    "-",
                    "--inputs",
                    inputs,
                    "--elements-per-chunk",
                    2,
                    stdin=exported,
                )
            )
        self.assertEqual(json.loads(replayed)["values"], [[2, 11]])
        double_stdin = command("replay-padded", "-", "--inputs", "-", stdin=exported)
        self.assertEqual(double_stdin.returncode, 2)
        self.assertIn("only one input document", double_stdin.stderr)


if __name__ == "__main__":
    unittest.main()
