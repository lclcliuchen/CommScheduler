import json
import subprocess
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as XML

from test_runtime_reader import _block, _document, _simple, _step

from msccl import (
    CatalogEntry,
    CatalogQuery,
    Request,
    RuntimeCatalog,
    RuntimeProtocol,
    Slot,
    Topology,
    compile_plan,
    export_msccl_xml,
    read_msccl_xml,
    simulate_runtime_message,
    simulate_runtime_program,
    validate_runtime_program,
)
from msccl.io import plan_document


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
        plain = read_msccl_xml(export_msccl_xml(plan, channels=2, reuse_scratch=True))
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
                document = export_msccl_xml(
                    plan, protocol=protocol, channels=2, reuse_scratch=True
                )
                low = read_msccl_xml(document)
                self.assertIs(low.stats.protocol, protocol)
                self.assertEqual(low.stats.max_bytes, 3 * data + 1)
                self.assertTrue(
                    all(
                        step.get("cnt") in ("0", "1")
                        for step in XML.fromstring(document).findall(".//step")
                    )
                )
                self.assertEqual(low.stats.traffic, plain.stats.traffic)
                query = CatalogQuery("allreduce", 3, 15, 4, protocol=protocol)
                result = simulate_runtime_message(low, query, inputs)
                self.assertEqual(
                    (result.elements_per_chunk, result.values, result.origins),
                    (5, expected, origins),
                )
                simple = simulate_runtime_message(
                    plain, CatalogQuery("allreduce", 3, 15, 4), inputs
                )
                self.assertEqual(
                    (result.values, result.origins), (simple.values, simple.origins)
                )

    def test_ll_fifo_has_eight_step_credits_and_rejects_a_ninth_wait(self):
        for protocol in (RuntimeProtocol.LL, RuntimeProtocol.LL128):
            with self.subTest(protocol=protocol):
                xml = _send_first_exchange(protocol, 8)
                program = read_msccl_xml(xml)
                inputs = [list(range(16)), list(range(100, 116))]
                result = simulate_runtime_program(program, inputs)
                expected = (
                    tuple(inputs[0][:8] + inputs[1][:8]),
                    tuple(inputs[0][8:] + inputs[1][8:]),
                )
                self.assertEqual(result.values, expected)
                with self.assertRaisesRegex(ValueError, "bounded peer FIFO cycle"):
                    read_msccl_xml(_send_first_exchange(protocol, 9))
                with self.assertRaisesRegex(ValueError, "bounded peer FIFO cycle"):
                    read_msccl_xml(xml.replace(f'proto="{protocol}"', 'proto="Simple"'))

    def test_protocol_profile_has_half_open_window_and_whole_scalar_alignment(self):
        plan = _program()
        plain = export_msccl_xml(plan)
        for protocol in (RuntimeProtocol.LL, RuntimeProtocol.LL128):
            with self.subTest(protocol=protocol):
                compact_window = export_msccl_xml(plan, protocol=protocol, max_bytes=81)
                self.assertEqual(read_msccl_xml(compact_window).stats.max_bytes, 81)
                # Imported low-latency programs can advertise larger windows.
                # The call still has to fit one interpreter grid iteration.
                baseline = export_msccl_xml(plan, protocol=protocol)
                wide_xml = baseline.replace(
                    f'maxBytes="{3 * protocol.data_bytes_per_step + 1}"',
                    'maxBytes="134217728"',
                )
                program = read_msccl_xml(wide_xml)
                size = program.stats.chunks_per_loop * protocol.data_bytes_per_step
                entry = _entry(
                    baseline, f"low-{protocol.value.lower()}", min_bytes=size
                )
                self.assertEqual(entry.first_compatible_bytes(8), size)
                with self.assertRaisesRegex(ValueError, "unreachable byte window"):
                    _entry(baseline, "bad-window", min_bytes=size - 1, max_bytes=size)
                query = CatalogQuery("allreduce", 3, size // 8, 8, protocol=protocol)
                with self.assertRaisesRegex(ValueError, "exceeds the budget"):
                    simulate_runtime_message(program, query, [], max_work_items=1)
                beyond = CatalogQuery("allreduce", 3, size // 8 + 3, 8)
                with self.assertRaisesRegex(ValueError, "single-grid payload limit"):
                    simulate_runtime_message(program, beyond, [])

                simple = _entry(plain, "simple", min_bytes=size + 1)
                low = _entry(wide_xml, "low")
                catalog = RuntimeCatalog((simple, low))
                self.assertEqual(catalog.select(query), low)
                self.assertEqual(catalog.select(beyond), simple)
                self.assertIn(
                    "single-grid payload limit", catalog.inspect(beyond)[0].reasons[0]
                )
                bad_alignment = CatalogQuery("allreduce", 3, size // 8 - 1, 8)
                self.assertIn(
                    "total elements do not divide evenly into loop chunks",
                    catalog.inspect(bad_alignment)[0].reasons,
                )
                wrong_protocol = CatalogQuery(
                    "allreduce", 3, size // 8, 8, protocol=RuntimeProtocol.SIMPLE
                )
                self.assertIsNone(catalog.select(wrong_protocol))
                self.assertIn(
                    "runtime protocol differs",
                    catalog.inspect(wrong_protocol)[0].reasons,
                )

    def test_low_latency_certificate_rejects_aliases_batch_and_stale_dependencies(self):
        xml = export_msccl_xml(_program(), protocol="LL")
        inplace = xml.replace('inplace="0"', 'inplace="1"').replace(
            'outofplace="1"', 'outofplace="0"'
        )
        with self.assertRaisesRegex(ValueError, "out-of-place multi-rank"):
            read_msccl_xml(inplace)
        root = XML.fromstring(xml)
        root.find(".//step[@type='s']").set("cnt", "2")
        with self.assertRaisesRegex(ValueError, "single-chunk instructions"):
            read_msccl_xml(_document(root))
        root = XML.fromstring(xml)
        for step in root.findall(".//step"):
            step.set("hasdep", "0")
        with self.assertRaisesRegex(ValueError, "publishing step"):
            read_msccl_xml(_document(root))
        with self.assertRaisesRegex(ValueError, "ordinary lowering"):
            export_msccl_xml(_program(), compact=True, protocol="LL128")
        singleton = compile_plan(Topology(1, ()), Request("allreduce", 1))
        with self.assertRaisesRegex(ValueError, "multiple ranks"):
            export_msccl_xml(singleton, protocol="LL")
        self.assertIs(
            validate_runtime_program(read_msccl_xml(xml)).protocol, RuntimeProtocol.LL
        )

    def test_cli_round_trips_verified_protocol_selection(self):
        root = Path(__file__).resolve().parents[1]
        plan = _program()
        with tempfile.TemporaryDirectory() as directory:
            document = subprocess.check_output(
                [
                    sys.executable,
                    "-m",
                    "msccl",
                    "export",
                    "-",
                    "--format",
                    "msccl-xml",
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
                [sys.executable, "-m", "msccl", "check-xml", str(fixture)],
                cwd=root,
                text=True,
            )
            self.assertEqual(json.loads(inspected)["protocol"], "LL128")
            command = [
                sys.executable,
                "-m",
                "msccl",
                "simulate-message",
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
