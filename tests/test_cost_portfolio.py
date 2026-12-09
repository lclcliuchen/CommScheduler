import json
import subprocess
import sys
import unittest
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

from test_performance import _PROFILE, _REPO, _fixture
from test_performance_exact import exhaustive_broadcast_cost

from commscheduler import (
    CatalogQuery,
    CustomRequest,
    LinkPerformance,
    PerformanceProfile,
    ReductionPerformance,
    Request,
    Slot,
    Topology,
    cost_portfolio_document,
    export_cost_portfolio_catalog,
    load_runtime_catalog,
    read_cost_portfolio,
    read_performance_profile,
    replay_runtime_message,
    select_portfolio_plan,
    synthesize_cost_portfolio,
    synthesize_plan_by_cost,
    verify_cost_portfolio,
)
from commscheduler.cost_portfolio import MAX_PORTFOLIO_SIZES
from commscheduler.exact import _Encoding, _ExactUnproved
from commscheduler.performance_exact import _CostSession

_SIZES = (384, 388, 400, 2400, 4800)
_ALLOWED = {"element_bytes": 4, "max_rounds": 2, "timeout_ms": 2500}


def _broadcast(sizes=_SIZES, chunks=(1, 2, 3), **kwargs):
    profile, shortcut, _ = _fixture()
    return synthesize_cost_portfolio(
        shortcut.request,
        profile,
        message_bytes=sizes,
        chunk_counts=chunks,
        **(_ALLOWED | kwargs),
    )


class PortfolioContracts(unittest.TestCase):
    @unittest.skipUnless(find_spec("z3"), "typed portfolio export requires z3-solver")
    def test_cli_exports_qualified_entries_and_rejects_wrong_width_before_writing(self):
        profile = read_performance_profile(
            json.loads(
                (_REPO / "examples/performance-allgather-profile.json").read_text()
            )
        )
        portfolio = synthesize_cost_portfolio(
            Request("allgather", 1),
            profile,
            message_bytes=(16,),
            chunk_counts=(1, 2),
            element_bytes=2,
            max_rounds=2,
            timeout_ms=2500,
        )
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            source = directory / "portfolio.json"
            source.write_text(json.dumps(cost_portfolio_document(portfolio)))
            output = directory / "valid"
            base = [
                sys.executable,
                "-m",
                "commscheduler",
                "export-portfolio-catalog",
                str(source),
            ]
            subprocess.run(
                [*base, str(output), "--dtype", "float16", "--dtype", "bfloat16"],
                check=True,
                text=True,
                capture_output=True,
            )
            manifest = json.loads((output / "catalog.json").read_text())
            self.assertEqual(manifest["entries"][0]["dtypes"], ["float16", "bfloat16"])
            excluded = directory / "invalid"
            status = subprocess.run(
                [*base, str(excluded), "--dtype", "float32"],
                check=False,
                text=True,
                capture_output=True,
            )
            self.assertIn("float32 replay requires 4 bytes", status.stderr)
            self.assertFalse(excluded.exists())

    @unittest.skipUnless(find_spec("z3"), "typed portfolio export requires z3-solver")
    def test_exported_portfolio_selects_only_qualified_datatypes(self):
        profile = read_performance_profile(
            json.loads(
                (_REPO / "examples/performance-allgather-profile.json").read_text()
            )
        )
        portfolio = synthesize_cost_portfolio(
            Request("allgather", 1),
            profile,
            message_bytes=(16, 32),
            chunk_counts=(1, 2),
            element_bytes=2,
            max_rounds=2,
            timeout_ms=2500,
        )
        manifest, assets = export_cost_portfolio_catalog(
            portfolio, dtypes=("float16", "bfloat16")
        )
        self.assertEqual(
            [row["dtypes"] for row in manifest["entries"]],
            [["float16", "bfloat16"]] * 2,
        )
        with self.assertRaisesRegex(ValueError, "float32 replay requires 4 bytes"):
            export_cost_portfolio_catalog(portfolio, dtypes=("float32",))

        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name, asset in assets.items():
                (root / name).write_bytes(asset)
            doc = root / "catalog.json"
            doc.write_text(json.dumps(manifest))
            catalog = load_runtime_catalog(doc)
        for dtype in ("float16", "bfloat16"):
            with self.subTest(dtype=dtype):
                query = CatalogQuery("allgather", 2, 4, 2, dtype=dtype)
                self.assertEqual(catalog.select(query).id, "message-16")
                result = replay_runtime_message(
                    catalog, query, ((1, 3, 5, 7), (11, 13, 17, 19))
                )
                self.assertEqual(
                    result.values, ((1.0, 3.0, 5.0, 7.0, 11.0, 13.0, 17.0, 19.0),) * 2
                )
        self.assertIsNone(
            catalog.select(CatalogQuery("allgather", 2, 2, 4, dtype="float32"))
        )
        self.assertIsNone(catalog.select(CatalogQuery("allgather", 2, 4, 2)))

    def test_local_stable_ties_sort_and_unaligned_point_without_solver(self):
        profile = PerformanceProfile(Topology(1, ()), ())
        plan = synthesize_cost_portfolio(
            Request("allreduce", 3),
            profile,
            message_bytes=(24, 12, 4),
            chunk_counts=(3, 2, 2),
            **_ALLOWED,
        )
        self.assertEqual([row.message_bytes for row in plan.points], [4, 12, 24])
        self.assertEqual(
            [row.status for row in plan.points], ["unaligned", "optimal", "optimal"]
        )
        self.assertEqual(select_portfolio_plan(plan, 12).request.chunks, 3)
        self.assertEqual(select_portfolio_plan(plan, 24).request.chunks, 2)
        self.assertIsNone(select_portfolio_plan(plan, 4))
        self.assertIsNone(select_portfolio_plan(plan, 8))
        saved = cost_portfolio_document(plan)
        self.assertEqual(read_cost_portfolio(saved), plan)
        for mutate, pattern in (
            (
                lambda doc: doc["points"][0].update({"plan_id": doc["plans"][0]["id"]}),
                "without an upper bound",
            ),
            (
                lambda doc: doc["points"][0]["proofs"][0].update({"lower_bound_ns": 0}),
                "cannot carry time bounds",
            ),
            (
                lambda doc: doc["points"][2].update(
                    {"plan_id": doc["points"][1]["plan_id"]}
                ),
                "lowest-cost chunk layout",
            ),
        ):
            changed = deepcopy(saved)
            mutate(changed)
            with (
                self.subTest(pattern=pattern),
                self.assertRaisesRegex(ValueError, pattern),
            ):
                read_cost_portfolio(changed)

    def test_custom_extents_and_built_in_rank_multiplier(self):
        custom = CustomRequest(
            (2, 1), (((Slot(0, 0),), (Slot(0, 1),), (Slot(0, 0),)), ((Slot(1, 0),),))
        )
        profile = PerformanceProfile(
            Topology(2, ()), (), reduction=ReductionPerformance(0, 1_000_000_000)
        )
        with self.assertRaisesRegex(ValueError, "not aligned"):
            synthesize_cost_portfolio(custom, profile, message_bytes=(8,), **_ALLOWED)
        result = synthesize_cost_portfolio(
            custom, profile, message_bytes=(12, 24), **_ALLOWED
        )
        self.assertEqual([point.duration_ns for point in result.points], [0, 0])
        self.assertEqual(len(result.plans), 1)
        document = cost_portfolio_document(result)
        self.assertEqual(read_cost_portfolio(document), result)
        self.assertEqual(
            verify_cost_portfolio(result, timeout_ms=500).reproved_sizes, (12, 24)
        )
        with self.assertRaisesRegex(ValueError, "declared chunk layout"):
            synthesize_cost_portfolio(
                custom, profile, message_bytes=(12,), chunk_counts=(1,), **_ALLOWED
            )
        document["chunk_counts"] = [1]
        with self.assertRaisesRegex(ValueError, "declared layout"):
            read_cost_portfolio(document)
        with self.assertRaisesRegex(ValueError, "common chunk count"):
            export_cost_portfolio_catalog(result)
        for collective in ("allgather", "alltoall", "reduce-scatter"):
            with self.subTest(collective=collective):
                with self.assertRaisesRegex(ValueError, "not aligned"):
                    synthesize_cost_portfolio(
                        Request(collective, 1), profile, message_bytes=(4,), **_ALLOWED
                    )
                impossible = synthesize_cost_portfolio(
                    Request(collective, 1),
                    profile,
                    message_bytes=(8, 16),
                    **_ALLOWED,
                )
                self.assertEqual(
                    [row.status for row in impossible.points], ["infeasible"] * 2
                )
                self.assertEqual(
                    verify_cost_portfolio(impossible, timeout_ms=500).reproved_sizes,
                    (8, 16),
                )

    def test_bounded_discrete_input_and_malformed_saved_data(self):
        for sizes, pattern in (
            ((), "at least one message size"),
            ((4, 4), "repeats message size"),
            ((0,), "message bytes"),
            ((2**63,), "signed 64-bit"),
            ((6,), "not aligned"),
            (range(4, 4 * (MAX_PORTFOLIO_SIZES + 2), 4), "at most"),
        ):
            with self.subTest(sizes=sizes), self.assertRaisesRegex(ValueError, pattern):
                _broadcast(sizes)
        profile = PerformanceProfile(Topology(1, ()), ())
        plan = synthesize_cost_portfolio(
            Request("allgather", 1), profile, message_bytes=(4, 8), **_ALLOWED
        )
        original = cost_portfolio_document(plan)
        for mutate, pattern in (
            (lambda doc: doc.update({"model": "unrecognized"}), "expected"),
            (lambda doc: doc.update({"chunk_counts": [1, 1]}), "distinct"),
            (lambda doc: doc["points"].reverse(), "increasing"),
            (lambda doc: doc["points"].clear(), "too many plans"),
            (
                lambda doc: doc["plans"][0]["plan"]["request"].update(
                    {"collective": "allreduce"}
                ),
                "search contract",
            ),
            (lambda doc: doc["plans"][0].update({"id": []}), "digests"),
            (
                lambda doc: doc["points"][0].update({"plan_id": "unknown"}),
                "unknown plan",
            ),
            (
                lambda doc: doc["points"][0].update({"status": "incomplete"}),
                "summarize",
            ),
            (
                lambda doc: doc["points"][0]["proofs"][0].update({"status": "forged"}),
                "unknown cost proof status",
            ),
            (
                lambda doc: doc["points"][0]["proofs"][0].update(
                    {"status": "unaligned"}
                ),
                "alignment",
            ),
            (
                lambda doc: doc["points"][0]["proofs"][0].update({"lower_bound_ns": 1}),
                "matching time bounds",
            ),
            (
                lambda doc: doc["points"][0]["proofs"][0].update({"detail": 123}),
                "must be text",
            ),
            (
                lambda doc: doc["points"][0]["proofs"][0].update({"chunks": 2}),
                "proofs must match",
            ),
            (
                lambda doc: doc["points"][0].update({"duration_ns": 100}),
                "independently priced",
            ),
            (
                lambda doc: doc["points"][0]["proofs"][0].update(
                    {"status": "cancelled", "lower_bound_ns": 1}
                ),
                "invalid time interval",
            ),
        ):
            changed = deepcopy(original)
            mutate(changed)
            with (
                self.subTest(pattern=pattern),
                self.assertRaisesRegex(ValueError, pattern),
            ):
                read_cost_portfolio(changed)


@unittest.skipUnless(find_spec("z3"), "the exact portfolio requires z3-solver")
class PortfolioSynthesis(unittest.TestCase):
    def test_shared_models_match_independent_enumeration_and_fresh_single_size(self):
        profile, shortcut, _ = _fixture()
        constructions, build = [], _Encoding.__init__

        def record(encoding, topology, goals, payloads, deadline):
            constructions.append(len(payloads))
            build(encoding, topology, goals, payloads, deadline)

        with patch.object(_Encoding, "__init__", record):
            portfolio = _broadcast(reversed(_SIZES), (3, 1, 2))
        self.assertEqual(constructions, [1, 2, 3])
        self.assertEqual(len(portfolio.plans), 3)
        self.assertEqual(
            [row.duration_ns for row in portfolio.points],
            [1384, 1388, 1400, 3200, 4400],
        )
        self.assertEqual(
            [row.plan_id for row in portfolio.points[:3]],
            [portfolio.points[0].plan_id] * 3,
        )
        for row in portfolio.points:
            count = row.message_bytes // 4
            direct = synthesize_plan_by_cost(
                shortcut.request,
                profile,
                count=count,
                chunk_counts=(1, 2, 3),
                **_ALLOWED,
            )
            optimum = min(
                exhaustive_broadcast_cost(profile, chunks, count, 2)
                for chunks in (1, 2, 3)
                if count % chunks == 0
            )
            self.assertEqual(row.lower_bound_ns, optimum)
            self.assertEqual(row.duration_ns, direct.cost.duration_ns)
        restored = read_cost_portfolio(cost_portfolio_document(portfolio))
        self.assertEqual(restored, portfolio)
        self.assertEqual(
            verify_cost_portfolio(restored, timeout_ms=2500).reproved_sizes, _SIZES
        )
        self.assertEqual(
            verify_cost_portfolio(
                restored, timeout_ms=2500, cancel=lambda: True
            ).unproved_sizes,
            _SIZES,
        )
        self.assertIsNone(select_portfolio_plan(restored, 392))

    def test_unknown_point_leaves_the_shared_model_usable_at_next_size(self):
        query = _Encoding._query
        calls = []

        def unknown_once(encoding, conditions, description):
            calls.append(encoding)
            if len(calls) == 1:
                raise _ExactUnproved("solver-unknown", "injected solver interruption")
            return query(encoding, conditions, description)

        with patch.object(_Encoding, "_query", unknown_once):
            portfolio = _broadcast((384, 4800), (1,))
        first, second = portfolio.points
        self.assertEqual(
            (first.status, first.proofs[0].status), ("incomplete", "solver-unknown")
        )
        self.assertEqual(
            (second.status, second.lower_bound_ns, second.duration_ns),
            ("optimal", 4800, 4800),
        )
        self.assertTrue(all(encoding is calls[0] for encoding in calls))
        self.assertEqual(
            read_cost_portfolio(cost_portfolio_document(portfolio)), portfolio
        )

    def test_cancel_between_sizes_and_inside_an_optimization(self):
        cancelled = Event()
        solve = _CostSession.solve

        def stop_after_first(session, **size):
            result = solve(session, **size)
            cancelled.set()
            return result

        with patch.object(_CostSession, "solve", stop_after_first):
            portfolio = _broadcast((384, 2400), cancel=cancelled.is_set)
        self.assertEqual(
            [point.status for point in portfolio.points], ["optimal", "incomplete"]
        )
        self.assertEqual(
            [proof.status for proof in portfolio.points[1].proofs], ["cancelled"] * 3
        )
        self.assertEqual(
            read_cost_portfolio(cost_portfolio_document(portfolio)), portfolio
        )
        self.assertIsNone(select_portfolio_plan(portfolio, 2400))

        cancelled.clear()
        query = _Encoding._query

        def stop_after_incumbent(encoding, conditions, description):
            model = query(encoding, conditions, description)
            cancelled.set()
            return model

        with patch.object(_Encoding, "_query", stop_after_incumbent):
            candidate = _broadcast((384, 2400), (1,), cancel=cancelled.is_set)
        first = candidate.points[0]
        self.assertEqual(
            (first.status, first.proofs[0].status), ("incomplete", "cancelled")
        )
        self.assertIsNotNone(first.plan_id)
        self.assertEqual(first.lower_bound_ns, 0)
        self.assertEqual(
            read_cost_portfolio(cost_portfolio_document(candidate)), candidate
        )
        with self.assertRaisesRegex(ValueError, "requires a proven plan"):
            export_cost_portfolio_catalog(candidate)

    def test_work_budget_cannot_turn_an_incumbent_into_a_proof(self):
        portfolio = _broadcast(max_work_items=800)
        first, *_, last = portfolio.points
        self.assertEqual(first.status, "optimal")
        self.assertEqual(last.status, "incomplete")
        self.assertTrue(any(proof.status == "work-limit" for proof in last.proofs))
        self.assertIsNone(select_portfolio_plan(portfolio, last.message_bytes))
        verification = verify_cost_portfolio(portfolio, timeout_ms=2500)
        self.assertIn(first.message_bytes, verification.reproved_sizes)
        self.assertNotIn(last.message_bytes, verification.reproved_sizes)

    def test_fresh_solver_rejects_consistent_but_false_optimality(self):
        document = cost_portfolio_document(_broadcast((384, 2400)))
        first, last = document["points"]
        last.update(plan_id=first["plan_id"], lower_bound_ns=3400, duration_ns=3400)
        document["plans"] = [
            row for row in document["plans"] if row["id"] == first["plan_id"]
        ]
        for proof in last["proofs"]:
            duration = 3400 if proof["chunks"] == 1 else 4000
            proof.update(lower_bound_ns=duration, upper_bound_ns=duration)
        restored = read_cost_portfolio(document)
        with self.assertRaisesRegex(ValueError, "contradicted.*2400 bytes"):
            verify_cost_portfolio(restored, timeout_ms=2500)
        with self.assertRaisesRegex(ValueError, "fixed root"):
            export_cost_portfolio_catalog(restored)

    def test_fresh_solver_rejects_false_nonwinning_partition(self):
        document = cost_portfolio_document(_broadcast((384,), max_rounds=1))
        point = document["points"][0]
        proof = point["proofs"][1]
        self.assertEqual(proof["status"], "infeasible")
        proof.update(status="optimal", lower_bound_ns=2000, upper_bound_ns=2000)
        restored = read_cost_portfolio(document)
        with self.assertRaisesRegex(ValueError, "contradicted for 2 chunks"):
            verify_cost_portfolio(restored, timeout_ms=2500)

    def test_cli_verify_selection_and_runtime_catalog(self):
        def cli(*args, check=True):
            return subprocess.run(
                [sys.executable, "-m", "commscheduler", *args],
                check=check,
                text=True,
                capture_output=True,
            )

        with TemporaryDirectory() as directory:
            path = Path(directory) / "portfolio.json"
            selected = Path(directory) / "plan.json"
            output = Path(directory) / "runtime"
            cli(
                "solve-portfolio",
                "--collective",
                "broadcast",
                "--root",
                "0",
                "--chunks",
                "1",
                "2",
                "3",
                "--profile",
                str(_PROFILE),
                "--element-bytes",
                "4",
                "--message-bytes",
                "2400",
                "384",
                "--max-rounds",
                "2",
                "--timeout-ms",
                "2500",
                "-o",
                str(path),
            )
            self.assertIsNone(
                json.loads(cli("check-portfolio", str(path)).stdout)["fresh_proof"]
            )
            report = json.loads(
                cli("check-portfolio", str(path), "--reprove-timeout-ms", "2500").stdout
            )
            self.assertEqual(report["fresh_proof"]["reproved_sizes"], [384, 2400])
            cli(
                "select-portfolio",
                str(path),
                "--message-bytes",
                "2400",
                "-o",
                str(selected),
            )
            original = selected.read_bytes()
            self.assertEqual(json.loads(original)["request"]["chunks"], 3)
            failed = cli(
                "select-portfolio",
                str(path),
                "--message-bytes",
                "2448",
                "-o",
                str(selected),
                check=False,
            )
            self.assertIn("no proven portfolio plan", failed.stderr)
            self.assertEqual(selected.read_bytes(), original)

            profile_path = _REPO / "examples" / "performance-allgather-profile.json"
            sizes = (64, 128, 256)
            cli(
                "solve-portfolio",
                "--collective",
                "allgather",
                "--chunks",
                "2",
                "1",
                "--profile",
                str(profile_path),
                "--message-bytes",
                *map(str, sizes),
                "--element-bytes",
                "4",
                "--max-rounds",
                "2",
                "--timeout-ms",
                "2500",
                "-o",
                str(path),
            )
            cli("export-portfolio-catalog", str(path), str(output))
            self.assertNotEqual(
                cli(
                    "export-portfolio-catalog", str(path), str(output), check=False
                ).returncode,
                0,
            )
            catalog = load_runtime_catalog(output / "catalog.json")
            self.assertEqual(len(catalog.entries), 3)
            for size in sizes:
                count = size // 8
                query = CatalogQuery("allgather", 2, count, 4)
                entry = catalog.select(query)
                self.assertEqual(
                    (entry.id, entry.min_bytes, entry.max_bytes),
                    (f"message-{size}", size, size + 1),
                )
                inputs = (tuple(range(count)), tuple(range(100, 100 + count)))
                result = replay_runtime_message(catalog, query, inputs)
                self.assertEqual(result.values, (inputs[0] + inputs[1],) * 2)
                self.assertEqual(
                    result.origins,
                    (
                        tuple(
                            (Slot(rank, i),) for rank in range(2) for i in range(count)
                        ),
                    )
                    * 2,
                )
            self.assertIsNone(catalog.select(CatalogQuery("allgather", 2, 9, 4)))

    def test_uniform_custom_catalog_uses_full_physical_count(self):
        topology = Topology.preset("line", 2)
        profile = PerformanceProfile(
            topology,
            tuple(
                LinkPerformance(edge.source, edge.target, 0, 1_000_000_000)
                for edge in topology.links
            ),
        )
        request = CustomRequest(
            (2, 2), (((Slot(1, 0),), (Slot(1, 1),)), ((Slot(0, 0),), (Slot(0, 1),)))
        )
        portfolio = synthesize_cost_portfolio(
            request, profile, message_bytes=(24,), **_ALLOWED
        )
        manifest, assets = export_cost_portfolio_catalog(portfolio)
        self.assertIn("request", manifest["entries"][0])
        self.assertEqual(set(assets), {"message-24.xml"})


if __name__ == "__main__":
    unittest.main()
