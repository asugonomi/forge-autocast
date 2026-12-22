import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from forge_autocast import catalog
from forge_autocast.routing import adapters
from forge_autocast.engine import Session


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cross_attn = torch.nn.Module()
        self.cross_attn.q_proj = torch.nn.Linear(5, 3)


class SessionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.path = self.folder / "a.safetensors"
        self.model = SimpleNamespace(blocks=[Block() for _ in range(28)])
        self.data = {}
        for index in range(28):
            base = f"lora_unet_blocks_{index}_cross_attn_q_proj."
            self.data[base+"lora_down.weight"] = torch.ones(2, 5)
            self.data[base+"lora_up.weight"] = torch.ones(3, 2)
            self.data[base+"alpha"] = torch.tensor(1.)
        save_file(self.data, self.path)

    def load(self):
        return adapters(self.model, [self.path], [1.])

    def test_scales(self):
        table, stats = self.load()
        self.assertEqual(len(table), 28)
        self.assertEqual(next(iter(table.values()))[0][3], .5)

    def test_missing(self):
        save_file(dict(list(self.data.items())[3:]), self.path)
        with self.assertRaises(ValueError):
            self.load()

    def test_unknown(self):
        save_file(dict(self.data, other=torch.zeros(1)), self.path)
        with self.assertRaises(ValueError):
            self.load()

    def test_identity(self):
        other = self.folder / "b.safetensors"
        other.write_bytes(self.path.read_bytes())
        with patch.object(catalog, "catalog", return_value={"A":self.path, "B":other}):
            with self.assertRaises(ValueError):
                catalog.pair_info(["A",1,"one","B",1,"two"])

    def test_local_words(self):
        self.path.with_suffix(".json").write_text('{"activation text":"a"}')
        with patch.object(catalog,"LOCAL",self.folder), patch.object(catalog,"STATE",self.folder/"state.json"):
            self.assertEqual(catalog.lookup(self.path)[0], "a")
            catalog.save(["A",1,"edited","B",1,"other"], [catalog.digest(self.path), "b"])
            self.assertEqual(catalog.lookup(self.path)[0], "edited")

    def test_cleanup(self):
        obj = SimpleNamespace(unet=SimpleNamespace(model=SimpleNamespace(diffusion_model=self.model)))
        p = SimpleNamespace(sd_model=SimpleNamespace(forge_objects=obj), prompts=["text"], c=object())
        cfg = dict(options=[False,5,2,False,False], hits=[[2],[3]], conditioning=p.c, prompt="text",
                   model=self.model, paths=[self.path], pair=["a",1.,"one","b",1.,"two"])
        state = SimpleNamespace(interrupted=False, skipped=False)
        def hooks():
            return sum(len(m._forward_hooks)+len(m._forward_pre_hooks) for b in self.model.blocks for m in b.modules())
        def fail():
            self.assertGreater(hooks(), 1)
            raise torch.OutOfMemoryError("synthetic")
        with patch.dict(sys.modules, modules=SimpleNamespace(shared=SimpleNamespace(state=state))):
            with self.assertRaises(torch.OutOfMemoryError):
                Session(p,cfg).sample(fail)
            self.assertEqual(hooks(), 0)
            state.interrupted = True
            with self.assertRaisesRegex(RuntimeError, "中断"):
                Session(p,cfg).sample(lambda: None)
            self.assertTrue(p.do_not_save_samples)
            self.assertEqual(hooks(), 0)
            cfg["model"] = object()
            with self.assertRaises(ValueError):
                Session(p,cfg).sample(fail)
            self.assertEqual(hooks(), 0)
