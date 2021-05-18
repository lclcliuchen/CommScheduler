import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


def command(*args, stdin=None):
    return subprocess.run(
        [sys.executable, "-m", "msccl", *map(str, args)],
        cwd=Path(__file__).resolve().parents[1], input=stdin,
        text=True, capture_output=True, timeout=10,
    )


class CLITests(unittest.TestCase):
    def assert_success(self, completed):
        self.assertEqual(completed.returncode, 0, completed.stderr)
        return completed.stdout

    def test_full_workflow_from_stdin_to_json_csv_and_dot(self):
        with TemporaryDirectory() as temporary:
            work = Path(temporary)
            topology = self.assert_success(command("topology", "ring", "--ranks", 3))
            self.assertEqual(json.loads(topology)["format"], "msccl.topology/v2")
            schedule = work / "schedule.json"
            self.assert_success(command(
                "plan", "allreduce", "--topology", "-", "--chunks", 2, "-o", schedule, stdin=topology,
            ))
            self.assertEqual(json.loads(schedule.read_text())["format"], "msccl.schedule/v2")

            stats = json.loads(self.assert_success(command("check", schedule)))
            self.assertEqual(stats["ranks"], 3)
            self.assertGreater(stats["reductions"], 0)
            result = self.assert_success(command("simulate", schedule, "--inputs", "-", stdin="[[1, 10], [2, 20], [3, 30]]"))
            self.assertEqual(json.loads(result), [[6, 60]] * 3)
            csv_text = self.assert_success(command("export", schedule, "--format", "csv"))
            self.assertIn("round,kind,sources,target_rank,target_slot", csv_text)
            dot_text = self.assert_success(command("export", schedule, "--format", "dot"))
            self.assertIn("r0 -> r1", dot_text)

    def test_rejected_input_does_not_replace_existing_output(self):
        with TemporaryDirectory() as temporary:
            schedule = Path(temporary) / "schedule.json"
            schedule.write_text("earlier output")
            result = command("plan", "allgather", "--topology", "-", "-o", schedule, stdin='{"ranks": 2}')
            self.assertEqual(result.returncode, 2)
            self.assertIn("invalid topology fields", result.stderr)
            self.assertEqual(schedule.read_text(), "earlier output")

    def test_only_one_input_may_use_standard_input(self):
        result = command("simulate", "-", "--inputs", "-", stdin="[]")
        self.assertEqual(result.returncode, 2)
        self.assertIn("only one input document", result.stderr)


if __name__ == "__main__":
    unittest.main()
