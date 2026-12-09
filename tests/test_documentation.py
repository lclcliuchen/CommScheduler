import re
import shlex
import unittest
from pathlib import Path
from urllib.parse import unquote, urlsplit

from commscheduler.__main__ import _parser

_ROOT = Path(__file__).resolve().parents[1]
_README = _ROOT / "README.md"
_LINK = re.compile(r"\[[^\]\n]+\]\(([^()\s]+)\)")
_NAMED_ANCHOR = re.compile(r'<a name="([^"]+)"></a>')
_SHELL = re.compile(r"^```sh\n(.*?)^```", re.MULTILINE | re.DOTALL)


def _headings(document, minimum=1):
    for marks, text in re.findall(r"^(#{1,6}) ([^\n]+)$", document, re.MULTILINE):
        if len(marks) >= minimum:
            yield re.sub(r"[^a-z0-9 _-]", "", text.lower()).replace(" ", "-")


class DocumentationTests(unittest.TestCase):
    def test_python_examples_appear_in_the_readme(self):
        index = _README.read_text(encoding="utf-8")
        for script in sorted((_ROOT / "examples").glob("*.py")):
            with self.subTest(script=script.name):
                self.assertIn(f"](examples/{script.name})", index)

    def test_repository_links_and_fragments_resolve(self):
        for path in (_README, *sorted((_ROOT / "docs").glob("*.md"))):
            for href in _LINK.findall(path.read_text(encoding="utf-8")):
                parts = urlsplit(href)
                if parts.scheme or parts.netloc:
                    continue
                target = path.parent / unquote(parts.path) if parts.path else path
                with self.subTest(path=path.name, href=href):
                    self.assertTrue(target.exists())
                    if parts.fragment:
                        document = target.read_text(encoding="utf-8")
                        anchors = set(_headings(document)) | set(
                            _NAMED_ANCHOR.findall(document)
                        )
                        self.assertIn(unquote(parts.fragment), anchors)

    def test_moved_guide_topics_retain_readme_anchors(self):
        index = _README.read_text(encoding="utf-8")
        anchors = set(_NAMED_ANCHOR.findall(index))
        for guide in sorted((_ROOT / "docs").glob("*.md")):
            relative = guide.relative_to(_ROOT).as_posix()
            for topic in _headings(guide.read_text(encoding="utf-8"), minimum=2):
                with self.subTest(guide=guide.name, topic=topic):
                    self.assertIn(topic, anchors)
                    self.assertIn(f"]({relative}#{topic})", index)

    def test_documented_cli_commands_parse(self):
        parser = _parser()
        for path in (_README, *sorted((_ROOT / "docs").glob("*.md"))):
            for block in _SHELL.findall(path.read_text(encoding="utf-8")):
                for line in block.replace("\\\n", " ").splitlines():
                    words = shlex.split(line, comments=True)
                    if "commscheduler" not in words:
                        continue
                    cmd = words[words.index("commscheduler") + 1 :]
                    with self.subTest(path=path.name, command=line):
                        self.assertTrue(callable(parser.parse_args(cmd).handler))
