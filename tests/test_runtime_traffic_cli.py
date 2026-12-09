import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from test_cli import command
from test_runtime_batches import _exchange

from commscheduler import RuntimeProtocol


class RuntimeTrafficCLITests(unittest.TestCase):
    def test_reports_batched_native_traffic_from_stdin(self):
        xml = _exchange(RuntimeProtocol.LL, (3,), (3,))
        flags = (
            "runtime-traffic",
            "alltoall",
            "--ranks",
            2,
            "--count",
            48,
            "--dtype",
            "int32",
        )
        result = command(*flags, "--xml", "-", stdin=xml)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["format"], "commscheduler.runtime-traffic/v1")
        self.assertIsNone(report["catalog_entry"])
        self.assertEqual(
            (report["chunk_bytes"], report["total_payload_bytes"]), (64, 384)
        )
        self.assertEqual(
            [
                (peer["proxy_steps"], peer["payload_bytes"])
                for peer in report["by_peer"]
            ],
            [(1, 192)] * 2,
        )
        duplicate_input = command(*flags, "--xml", "-", "--topology", "-", stdin=xml)
        self.assertEqual(duplicate_input.returncode, 2)
        self.assertIn("only one input document", duplicate_input.stderr)

    def test_uses_the_catalog_dispatch_rules_before_counting_traffic(self):
        xml = _exchange(RuntimeProtocol.LL128, (3,), (3,)).encode()
        with TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "exchange.xml").write_bytes(xml)
            catalog = path / "catalog.json"
            catalog.write_text(
                json.dumps(
                    {
                        "format": "commscheduler.runtime-catalog/v2",
                        "entries": [
                            {
                                "id": "grouped",
                                "xml": "exchange.xml",
                                "sha256": sha256(xml).hexdigest(),
                                "dtypes": ["float16"],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            flags = (
                "runtime-traffic",
                "alltoall",
                "--ranks",
                2,
                "--count",
                48,
                "--catalog",
                catalog,
            )
            choice = command(*flags, "--dtype", "float16")
            self.assertEqual(choice.returncode, 0, choice.stderr)
            report = json.loads(choice.stdout)
            self.assertEqual(
                (report["catalog_entry"], report["total_payload_bytes"]),
                ("grouped", 192),
            )
            missing = command(*flags, "--dtype", "int32")
            self.assertEqual(missing.returncode, 2)
            self.assertIn("no catalog program is compatible", missing.stderr)
