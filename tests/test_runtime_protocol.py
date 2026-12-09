import json
import subprocess
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as XML

from test_runtime_reader import _block, _document, _simple, _step

from commscheduler import (
    CatalogEntry,
    CatalogQuery,
    Request,
    RuntimeCatalog,
    RuntimeProtocol,
    Slot,
    Topology,
    compile_plan,
    export_commscheduler_xml,
    read_commscheduler_xml,
    replay_runtime_message,
    replay_runtime_program,
    validate_runtime_program,
)
from commscheduler.io import plan_document
from commscheduler.runtime_reader import _execute_chunks


def _send_first_exchange(protocol, chunks):
    slots = 2 * chunks
    root = _simple("alltoall", slots, [(slots, slots, 0)] * 2)
    root.set("proto", protocol.value)
    for rank, peer in ((0, 1), (1, 0)):
        block = _block(root[rank], peer, peer)
        for offset in range(chunks):
            _step(block, "s", source=("i", chunks * peer + offset))
        for offset in range(chunks):
            _step(block, "r", target=("o", chunks * peer + offset))
        local = _block(root[rank])
        for offset in range(chunks):
            slot = chunks * rank + offset
            _step(local, "cpy", source=("i", slot), target=("o", slot))
    return _document(root)


def _program(collective="allreduce"):
    return compile_plan(
        Topology.preset("complete", 3, capacity=3), Request(collective, 3)
    )


def _entry(program, id, priority=0, **options):
    document = program.encode()
    return CatalogEntry(
        id,
        f"{id}.xml",
        sha256(document).hexdigest(),
        document,
        priority=priority,
        **options,
    )


class RuntimeProtocolTests(unittest.TestCase):
    def test_low_latency_export_values_and_all_contributor_slots(self):
        plan = _program()
        plain = read_commscheduler_xml(export_commscheduler_xml(plan, channels=2, reuse_scratch=True))
        self.assertEqual(plain.stats.protocol, RuntimeProtocol.SIMPLE)
        inputs = [[rank * 100 + index for index in range(15)] for rank in range(3)]
        expected = (tuple(300 + 3 * offset for offset in range(15)),) * 3
        origins = (
            tuple(
                tuple(Slot(rank, offset) for rank in range(3)) for offset in range(15)
            ),
        ) * 3
        for protocol, data in (
            (RuntimeProtocol.LL, 32768),
            (RuntimeProtocol.LL128, 576000),
        ):
            with self.subTest(protocol=protocol):
                document = export_commscheduler_xml(
                    plan, protocol=protocol, channels=2, reuse_scratch=True
                )
                low = read_commscheduler_xml(document)
                self.assertIs(low.stats.protocol, protocol)
                self.assertEqual(low.stats.max_bytes, 3 * data + 1)
                self.assertEqual(low.stats.protocol.data_bytes_per_step, data)
                self.assertTrue(
                    all(
                        step.get("cnt") in ("0", "1")
                        for step in XML.fromstring(document).findall(".//step")
                    )
                )
                self.assertEqual(low.stats.traffic, plain.stats.traffic)
                query = CatalogQuery("allreduce", 3, 15, 4, protocol=protocol)
                result = replay_runtime_message(low, query, inputs)
                self.assertEqual(
                    (result.elements_per_chunk, result.values, result.origins),
                    (5, expected, origins),
                )
                self.assertEqual(result.grid_iterations, 1)
                simple = replay_runtime_message(
                    plain, CatalogQuery("allreduce", 3, 15, 4), inputs
                )
                self.assertIsNone(simple.grid_iterations)
                self.assertEqual(
                    (result.values, result.origins), (simple.values, simple.origins)
                )

    def test_ll_fifo_has_eight_step_credits_and_rejects_a_ninth_wait(self):
        for protocol in (RuntimeProtocol.LL, RuntimeProtocol.LL128):
            with self.subTest(protocol=protocol):
                xml = _send_first_exchange(protocol, 8)
                program = read_commscheduler_xml(xml)
                inputs = [list(range(16)), list(range(100, 116))]
                result = replay_runtime_program(program, inputs)
                expected = (
                    tuple(inputs[0][:8] + inputs[1][:8]),
                    tuple(inputs[0][8:] + inputs[1][8:]),
                )
                self.assertEqual(result.values, expected)
                with self.assertRaisesRegex(ValueError, "bounded peer FIFO cycle"):
                    read_commscheduler_xml(_send_first_exchange(protocol, 9))
                with self.assertRaisesRegex(ValueError, "bounded peer FIFO cycle"):
                    read_commscheduler_xml(xml.replace(f'proto="{protocol}"', 'proto="Simple"'))

    def test_protocol_profile_has_half_open_window_and_whole_scalar_alignment(self):
        plan = _program("alltoall")
        ranks = plan.topology.ranks
        chunks = ranks * plan.request.chunks
        for protocol in (RuntimeProtocol.LL, RuntimeProtocol.LL128):
            with self.subTest(protocol=protocol):
                compact_window = export_commscheduler_xml(plan, protocol=protocol, max_bytes=81)
                self.assertEqual(read_commscheduler_xml(compact_window).stats.max_bytes, 81)
                size = chunks * protocol.data_bytes_per_step * 65_536
                baseline = export_commscheduler_xml(
                    plan, protocol=protocol, max_bytes=size + 100
                )
                self.assertEqual(read_commscheduler_xml(baseline).stats.max_bytes, size + 1)
                wide_xml = baseline.replace(
                    f'maxBytes="{size + 1}"',
                    f'maxBytes="{size + 100}"',
                )
                program = read_commscheduler_xml(wide_xml)
                self.assertEqual(program.stats.supported_max_bytes, size + 1)
                entry = _entry(
                    baseline, f"low-{protocol.value.lower()}", min_bytes=size
                )
                self.assertEqual(entry.first_compatible_bytes(8), size)
                with self.assertRaisesRegex(ValueError, "unreachable byte window"):
                    _entry(baseline, "bad-window", min_bytes=size - 1, max_bytes=size)
                count = size // (ranks * 8)
                query = CatalogQuery("alltoall", ranks, count, 8, protocol=protocol)
                with self.assertRaisesRegex(ValueError, "exceeds the budget"):
                    replay_runtime_message(program, query, [], max_work_items=1)
                beyond = CatalogQuery("alltoall", ranks, count + plan.request.chunks, 8)
                with self.assertRaisesRegex(ValueError, "grid iteration limit"):
                    replay_runtime_message(program, beyond, [])

                plain = export_commscheduler_xml(plan, max_bytes=size + 100)
                simple = _entry(plain, "simple", min_bytes=size + 1)
                low = _entry(wide_xml, "low")
                catalog = RuntimeCatalog((simple, low))
                self.assertEqual(catalog.select(query), low)
                self.assertEqual(catalog.select(beyond), simple)
                self.assertIn(
                    "message exceeds the protocol's grid iteration limit",
                    catalog.inspect(beyond)[0].reasons,
                )
                bad_alignment = CatalogQuery("alltoall", ranks, count - 1, 8)
                self.assertIn(
                    "total elements do not divide evenly into loop chunks",
                    catalog.inspect(bad_alignment)[0].reasons,
                )
                wrong_protocol = CatalogQuery(
                    "alltoall", ranks, count, 8, protocol=RuntimeProtocol.SIMPLE
                )
                self.assertIsNone(catalog.select(wrong_protocol))
                self.assertIn(
                    "runtime protocol differs",
                    catalog.inspect(wrong_protocol)[0].reasons,
                )

    def test_ll128_allreduce_catalog_ends_at_the_signed_dispatch_bound(self):
        protocol = RuntimeProtocol.LL128
        plan = _program()
        near_grid_limit = plan.request.chunks * protocol.data_bytes_per_step * 65_536
        xml = export_commscheduler_xml(plan, protocol=protocol, max_bytes=near_grid_limit + 1)
        self.assertEqual(
            read_commscheduler_xml(xml).stats.supported_max_bytes, near_grid_limit + 1
        )
        with self.assertRaisesRegex(ValueError, "unreachable byte window for float64"):
            _entry(xml, "unreachable", min_bytes=1 << 34, dtypes=("float64",))
        entry = _entry(xml, "valid", dtypes=("float64",))
        largest = ((1 << 31) - 1) // plan.request.chunks * plan.request.chunks * 8
        self.assertEqual(
            entry.compatible_message_bytes(8, dtype="float64")[-1], largest
        )

    def test_multiple_grids_use_full_chunk_strides_and_preserve_input_origins(self):
        plan = compile_plan(Topology.preset("complete", 2), Request("alltoall", 1))
        protocol = RuntimeProtocol.LL
        step = 4096
        document = export_commscheduler_xml(plan, protocol=protocol, max_bytes=256 * 1024)
        catalog = RuntimeCatalog((_entry(document, "multi"),))
        for width, slices in (
            (step - 1, (step - 1,)),
            (step, (step,)),
            (step + 1, (step, 1)),
            (2 * step + 7, (step, step, 7)),
        ):
            with self.subTest(width=width):
                values = [
                    list(range(2 * width)),
                    list(range(100_000, 100_000 + 2 * width)),
                ]
                query = CatalogQuery("alltoall", 2, width, 8, protocol=protocol)
                with patch(
                    "commscheduler.message._execute_chunks", wraps=_execute_chunks
                ) as replay:
                    result = replay_runtime_message(catalog, query, values)
                self.assertEqual(result.grid_iterations, len(slices))
                self.assertEqual(result.catalog_id, "multi")
                self.assertEqual(
                    tuple(len(call.args[1][0][0]) for call in replay.call_args_list),
                    slices,
                )
                for rank, row in enumerate(result.values):
                    self.assertEqual(
                        row,
                        tuple(
                            scalar
                            for other in values
                            for scalar in other[rank * width : (rank + 1) * width]
                        ),
                    )
                    self.assertTrue(
                        all(
                            origins == (Slot(sender, rank * width + lane),)
                            for index, origins in enumerate(result.origins[rank])
                            for sender, lane in (divmod(index, width),)
                        )
                    )

        old_window = _entry(
            export_commscheduler_xml(plan, protocol=protocol, max_bytes=2 * 32768 + 1), "old"
        )
        past = CatalogQuery("alltoall", 2, step + 1, 8)
        self.assertIsNone(RuntimeCatalog((old_window,)).select(past))
        with self.assertRaisesRegex(ValueError, "outside the runtime XML byte window"):
            replay_runtime_message(old_window.program, past, [])

    def test_low_latency_certificate_rejects_aliases_batch_and_stale_dependencies(self):
        xml = export_commscheduler_xml(_program(), protocol="LL")
        inplace = _send_first_exchange(RuntimeProtocol.LL, 2).replace(
            'inplace="0"', 'inplace="1"'
        )
        with self.assertRaisesRegex(
            ValueError, "in-place runtime XML requires allreduce"
        ):
            read_commscheduler_xml(inplace)
        root = XML.fromstring(xml)
        root.find(".//step[@type='re']").set("cnt", "2")
        with self.assertRaisesRegex(ValueError, "reductions require a single chunk"):
            read_commscheduler_xml(_document(root))
        root = XML.fromstring(xml)
        for step in root.findall(".//step"):
            step.set("hasdep", "0")
        with self.assertRaisesRegex(ValueError, "publishing step"):
            read_commscheduler_xml(_document(root))
        singleton = compile_plan(Topology(1, ()), Request("allreduce", 1))
        with self.assertRaisesRegex(ValueError, "multiple ranks"):
            export_commscheduler_xml(singleton, protocol="LL")
        self.assertIs(
            validate_runtime_program(read_commscheduler_xml(xml)).protocol, RuntimeProtocol.LL
        )

    def test_rejects_malformed_protocol_and_native_layout_declarations(self):
        baseline = _send_first_exchange(RuntimeProtocol.LL128, 2)
        parsed = XML.fromstring(baseline)
        cases = (
            (None, "UTF-8 text or bytes"),
            (baseline.replace("<gpu", "extra<gpu", 1), "unexpected text"),
            (baseline.replace('proto="LL128"', 'proto="ll128"'), "protocol must be"),
            (baseline.replace('name="fixture"', 'name=" "'), "algorithm name"),
            (
                baseline.replace('nchunksperloop="4"', 'nchunksperloop="3"'),
                "divide evenly across ranks",
            ),
            (baseline.replace('ngpus="2"', 'ngpus="3"'), "GPU count does not match"),
            (baseline.replace('<gpu id="1"', '<gpu id="0"'), "repeats GPU"),
            (baseline.replace('i_chunks="4"', 'i_chunks="3"', 1), "disagrees with"),
            (
                baseline.replace('coll="alltoall" i', 'coll="custom" i').replace(
                    'i_chunks="4"', 'i_chunks="3"', 1
                ),
                "custom runtime XML buffers",
            ),
            (
                baseline.replace('srcbuf="i"', 'srcbuf="q"', 1),
                "unknown runtime XML buffer",
            ),
            (
                baseline.replace('<step s="0"', '<step s="3"', 1),
                "consecutive leaf elements",
            ),
            (
                baseline.replace('send="1"', 'send="0"', 1),
                "peer cannot be its own rank",
            ),
            (
                baseline.replace('send="1"', 'send="-1"', 1),
                "no matching peer declaration",
            ),
            (
                baseline.replace('s_chunks="0"', 's_chunks="-1"', 1),
                "s_chunks must be between",
            ),
        )
        for document, issue in cases:
            with self.subTest(issue=issue), self.assertRaisesRegex(ValueError, issue):
                read_commscheduler_xml(document)

        parsed[0][1].set("id", "0")
        with self.assertRaisesRegex(ValueError, "repeats rank 0 threadblock"):
            read_commscheduler_xml(_document(parsed))
        parsed[0][1].set("id", "1")
        for _ in range(257):
            _step(parsed[0][1], "cpy", source=("i", 0), target=("o", 0))
        with self.assertRaisesRegex(ValueError, "at most 256 steps"):
            read_commscheduler_xml(_document(parsed))
        parsed = XML.fromstring(baseline)
        parsed.set("maxBytes", str((1 << 63) - 1))
        parsed[0].set("s_chunks", "3")
        with self.assertRaisesRegex(
            ValueError, "scratch allocation exceeds native size range"
        ):
            read_commscheduler_xml(_document(parsed))

    def test_ll_dependency_budget_and_unmatched_credit_sequences(self):
        def many_waits(nops):
            root = _simple("allreduce", 1, [(1, 1, 1), (1, 1, 1)])
            root.set("proto", "LL")
            writer = _block(root[0])
            _step(writer, "cpy", source=("i", 0), target=("s", 0), publish=1)
            reader = _block(root[0])
            for _ in range(nops):
                _step(reader, "nop", count=0, wait=(0, 0))
            _step(reader, "cpy", source=("s", 0), target=("o", 0), wait=(0, 0))
            return root

        read_commscheduler_xml(_document(many_waits(63)))
        with self.assertRaisesRegex(ValueError, "bounded dependency list"):
            read_commscheduler_xml(_document(many_waits(64)))
        root = many_waits(1)
        root[0][1][0].set("hasdep", "1")
        with self.assertRaisesRegex(ValueError, "nop must wait without publishing"):
            read_commscheduler_xml(_document(root))

        exchange = _send_first_exchange(RuntimeProtocol.LL128, 2)
        root = XML.fromstring(exchange)
        root[1][0].remove(root[1][0][-1])
        with self.assertRaisesRegex(ValueError, "FIFO instruction counts do not pair"):
            read_commscheduler_xml(_document(root))
        for path, value, reason in (
            ("_MAX_BLOCKS", 1, "per-rank threadblock limit"),
            ("_MAX_PEERS", 0, "channel peer limit"),
            ("_MAX_VALUES", 3, "layout exceeds the value limit"),
            ("_MAX_EVENTS", 3, "CPU event limit"),
        ):
            with (
                self.subTest(path=path),
                patch(f"commscheduler.runtime_reader.{path}", value),
                self.assertRaisesRegex(ValueError, reason),
            ):
                read_commscheduler_xml(exchange)

    def test_cli_round_trips_verified_protocol_selection(self):
        root = Path(__file__).resolve().parents[1]
        plan = _program()
        with tempfile.TemporaryDirectory() as directory:
            document = subprocess.check_output(
                [
                    sys.executable,
                    "-m",
                    "commscheduler",
                    "export",
                    "-",
                    "--format",
                    "commscheduler-xml",
                    "--protocol",
                    "LL128",
                ],
                input=json.dumps(plan_document(plan)),
                cwd=root,
                text=True,
            )
            fixture = Path(directory) / "candidate.xml"
            fixture.write_text(document)
            inspected = subprocess.check_output(
                [sys.executable, "-m", "commscheduler", "check-xml", str(fixture)],
                cwd=root,
                text=True,
            )
            self.assertEqual(json.loads(inspected)["protocol"], "LL128")
            command = [
                sys.executable,
                "-m",
                "commscheduler",
                "replay-message",
                "allreduce",
                "--xml",
                str(fixture),
                "--ranks",
                "3",
                "--count",
                "3",
                "--element-bytes",
                "8",
                "--inputs",
                "-",
                "--protocol",
            ]
            inputs = json.dumps([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
            accepted = subprocess.run(
                [*command, "LL128"],
                text=True,
                cwd=root,
                input=inputs,
                capture_output=True,
                check=True,
            )
            refused = subprocess.run(
                [*command, "LL"],
                text=True,
                cwd=root,
                input=inputs,
                capture_output=True,
                check=False,
            )
        self.assertEqual(json.loads(accepted.stdout)["values"], [[12, 15, 18]] * 3)
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("runtime program protocol does not match", refused.stderr)


if __name__ == "__main__":
    unittest.main()
