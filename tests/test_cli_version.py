import io
import unittest
from contextlib import redirect_stdout

from commscheduler import __version__
from commscheduler.__main__ import main


class VersionTests(unittest.TestCase):
    def test_cli_reports_package_version(self):
        output = io.StringIO()
        with redirect_stdout(output), self.assertRaises(SystemExit) as raised:
            main(["--version"])
        self.assertEqual(raised.exception.code, 0)
        self.assertTrue(output.getvalue().strip().endswith(__version__))
