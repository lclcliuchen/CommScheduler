import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from test_cli import command

from commscheduler import (
    NvidiaGpuIdentity,
    bind_nvidia_gpu_inventory,
    parse_nvidia_gpu_inventory,
    parse_nvidia_smi_topology,
)

_UUID_A = "GPU-13371337-8080-4070-8030-0123456789ab"
_UUID_B = "GPU-26542654-9090-4090-9040-abcdef001122"
_UUID_C = "GPU-39913991-7070-4010-8010-0123abcdef99"
_CAPTURE = "GPU4 GPU1\nGPU1 NV3 X\nGPU4 X NV5\n"


class GpuInventoryTests(unittest.TestCase):
    def test_cli_outputs_stable_identifiers_in_selected_rank_order(self):
        with TemporaryDirectory() as directory:
            capture = Path(directory) / "smi.txt"
            capture.write_text(_CAPTURE, encoding="utf-8")
            inventory = f"4,{_UUID_A},0000:F2:00.0\n1,{_UUID_B},0000:AF:00.0"
            result = command(
                "import-topology",
                capture,
                "--devices",
                "GPU1",
                "GPU4",
                "--gpu-inventory",
                "-",
                "--format",
                "ranks",
                stdin=inventory,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            document = json.loads(result.stdout)
            self.assertEqual(
                [(row["device"], row["uuid"], row["pci_bus_id"]) for row in document],
                [
                    ("GPU1", _UUID_B, "00000000:af:00.0"),
                    ("GPU4", _UUID_A, "00000000:f2:00.0"),
                ],
            )
            broken = command(
                "import-topology",
                capture,
                "--gpu-inventory",
                "-",
                "--format",
                "ranks",
                stdin=f"4,{_UUID_A},0000:F2:00.0\n",
            )
            self.assertEqual(broken.returncode, 2, broken.stderr)
            self.assertIn("missing selected devices", broken.stderr)

    def test_bind_uses_labels_and_preserves_the_selected_gpu_order(self):
        inventory = parse_nvidia_gpu_inventory(
            f"\ufeffindex,uuid,pci.bus_id\r\n7, {_UUID_C}, 00000000:08:00.0\r\n"
            f'1, {_UUID_B}, 0000:AF:00.0\r\n4, "{_UUID_A.upper()}", 00000000:F2:00.0\r\n'
        )
        self.assertEqual([entry.label for entry in inventory], ["GPU7", "GPU1", "GPU4"])
        bound = bind_nvidia_gpu_inventory(
            parse_nvidia_smi_topology(_CAPTURE), inventory
        )
        self.assertEqual(
            bound,
            (
                NvidiaGpuIdentity(4, _UUID_A, "00000000:f2:00.0"),
                NvidiaGpuIdentity(1, _UUID_B, "00000000:af:00.0"),
            ),
        )
        selected = parse_nvidia_smi_topology(_CAPTURE).select_devices(("GPU1",))
        self.assertEqual(bind_nvidia_gpu_inventory(selected, inventory), (bound[1],))

    def test_rejects_missing_and_ambiguous_physical_identifiers(self):
        first = f"1,{_UUID_A},0000:20:00.0\n"
        for data, wording in (
            ("", "at least one device"),
            ("GPU1,wrong,0000:01:00.0", "requires index"),
            ("1,GPU-dead,0000:01:00.0", "complete NVIDIA GPU UUID"),
            (f"1,{_UUID_A},0000:01:20.0", "physical PCI bus address"),
            (f"1,{_UUID_A},N/A", "physical PCI bus address"),
            (first + f"1,{_UUID_B},0000:21:00.0", "repeats index"),
            (first + f"4,{_UUID_A},0000:21:00.0", "repeats UUID"),
            (first + f"4,{_UUID_B},00000000:20:00.0", "repeats PCI bus address"),
            ('"1", "gpu', "invalid GPU inventory CSV"),
        ):
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, wording):
                parse_nvidia_gpu_inventory(data)
        parsed = parse_nvidia_smi_topology(_CAPTURE)
        with self.assertRaisesRegex(ValueError, "missing selected devices.*GPU4"):
            bind_nvidia_gpu_inventory(parsed, parse_nvidia_gpu_inventory(first))
        with self.assertRaisesRegex(TypeError, "must be text"):
            parse_nvidia_gpu_inventory(b"")
        with self.assertRaisesRegex(TypeError, "ImportedNvidiaTopology"):
            bind_nvidia_gpu_inventory(parsed.topology, ())
        with self.assertRaisesRegex(TypeError, "NvidiaGpuIdentity records"):
            bind_nvidia_gpu_inventory(parsed, ("GPU4",))
