import unittest

import torch

from forge_autocast.refinement import checkpoints, continuous, refine


class Updating(unittest.TestCase):
    def test_steps(self):
        self.assertEqual(checkpoints(2, 30), {5, 11, 19})
        self.assertEqual(checkpoints(11, 30), {19})
        self.assertFalse(checkpoints(3, 5))

    def test_follow(self):
        prev = torch.tensor([[1., 1., 0., 0., 0.], [0., 0., 1., 1., 0.]])
        new = torch.tensor([[1., 1., 1., 0., 0.], [0., 0., 0., 1., 0.]])
        result, info = continuous(prev, new)
        self.assertTrue(info['applied'])
        self.assertGreater(result[0, 2], .6)
        self.assertTrue((result.sum(0) <= 1.00001).all())
        self.assertTrue((result[:, 4] == 0).all())

    def test_protect(self):
        prev = torch.eye(3)
        for proposed in [prev.flip(0), prev * float("nan"), prev * 2, prev * 0, torch.ones(3, 3)/3]:
            result, info = continuous(prev, proposed)
            self.assertFalse(info["applied"])
            self.assertIs(result, prev)
        out, info = refine(prev, [], (1,3), 0, False)
        self.assertFalse(info["applied"])
        self.assertIs(out, prev)
