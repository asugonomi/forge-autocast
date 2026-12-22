import sys
import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from forge_autocast.routing import adapters, block_sources


class MappingTests(unittest.TestCase):
    def setUp(self):
        self.ids = [0]*13 + list(range(1, 28))
        layer = lambda: SimpleNamespace(cross_attn=torch.nn.Module())
        units = [layer() for _ in self.ids]
        for unit in units:
            unit.cross_attn.q_proj = torch.nn.Linear(2, 3, bias=False)
            unit.named_modules = lambda u=unit: [('cross_attn.q_proj', u.cross_attn.q_proj)]
        self.model = SimpleNamespace(blocks=units)
        backend = SimpleNamespace(BLOCK_MAPPINGS={(28, 40): self.ids})
        mock = patch.dict(sys.modules, {'backend.nn.anima': backend})
        mock.start()
        self.addCleanup(mock.stop)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)/'m.safetensors'
        self.data = {}
        for i in range(28):
            base = f'lora_unet_blocks_{i}_cross_attn_q_proj.'
            self.data[base+'lora_down.weight'] = torch.full((1,2), float(i))
            self.data[base+'lora_up.weight'] = torch.ones(3,1)
        save_file(self.data, self.path)

    def test_expanded_depth_and_strength(self):
        table, stats = adapters(self.model, [self.path], [.75])
        self.assertEqual(len(table), 40)
        self.assertEqual(sum(stats[0].values()), 40)
        for unit, n in zip(self.model.blocks, self.ids):
            parts = table[unit.cross_attn.q_proj]
            self.assertEqual(len(parts), 1)
            self.assertEqual(parts[0][1][0, 0].item(), n)
            self.assertEqual(parts[0][3], .75)

    def test_invalid_map(self):
        self.ids[-1] = 26
        with self.assertRaises(ValueError):
            block_sources(40)
        with self.assertRaises(ValueError):
            block_sources(39)

    def test_partial(self):
        save_file(dict(list(self.data.items())[2:]), self.path)
        with self.assertRaises(ValueError):
            adapters(self.model, [self.path], [1])

    def test_second_instance_shape(self):
        self.model.blocks[1].cross_attn.q_proj = torch.nn.Linear(2,4)
        with self.assertRaises(ValueError):
            adapters(self.model, [self.path], [1])
