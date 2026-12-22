import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from forge_autocast.catalog import card_trigger


class CardTriggerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "test.v2.safetensors"
        self.item = SimpleNamespace(filename=str(self.path), metadata={})
        networks = SimpleNamespace(available_networks={"test": self.item})
        mock = patch.dict(sys.modules, {"networks": networks})
        mock.start()
        self.addCleanup(mock.stop)

    def write(self, suffix, obj):
        self.path.with_suffix(suffix).write_text(json.dumps(obj), encoding="utf8")

    def test_activation_has_priority(self):
        self.write(".json", {"activation text": "custom, glasses"})
        self.write(".civitai.info", {"trainedWords": ["fallback"]})
        self.assertEqual(card_trigger("test"), "custom, glasses")

    def test_sidecar_can_change(self):
        self.write(".civitai.info", {"trainedWords": ["one", "two"]})
        self.assertEqual(card_trigger("test"), "one, two")
        self.write(".civitai.info", {"trainedWords": ["three"]})
        self.assertEqual(card_trigger("test"), "three")

    def test_metadata_and_missing_trigger(self):
        self.assertEqual(card_trigger("test"), "")
        self.item.metadata = {"modelspec.trigger_phrase": "hat"}
        self.assertEqual(card_trigger("test"), "hat")

    def test_reject_paths_and_network_tags(self):
        self.write(".json", {"trigger": "private"})
        self.assertEqual(card_trigger(str(self.path)), "")
        self.write(".json", {"trigger": "<lora:extra:1>"})
        self.assertEqual(card_trigger("test"), "")
