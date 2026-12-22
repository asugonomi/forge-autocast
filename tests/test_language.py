import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from forge_autocast.language import language
from forge_autocast.prompt import DIRECT
from forge_autocast.regional import parse_lines


class LanguageTests(unittest.TestCase):
    def test_default_and_unknown(self):
        for opts in (None, SimpleNamespace(forge_autocast_language="unknown")):
            with patch.dict(sys.modules, {"modules.shared": SimpleNamespace(opts=opts)}):
                self.assertEqual(language(), "ja")

    def test_error_and_wire_format(self):
        opts = SimpleNamespace()
        with patch.dict(sys.modules, {"modules.shared": SimpleNamespace(opts=opts)}):
            for selection, error in [("English", "one person per line"), ("日本語", "1人1行")]:
                opts.forge_autocast_language = selection
                with self.assertRaisesRegex(ValueError, error):
                    parse_lines("invalid")
                self.assertEqual(parse_lines("A: 赤い服\nB: blue jacket"), ["赤い服", "blue jacket"])
                self.assertEqual(DIRECT, "人物別入力")
