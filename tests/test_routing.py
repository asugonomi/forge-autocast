import unittest
from types import SimpleNamespace
import torch

from forge_autocast.routing import residual, estimate, locate


class Routing(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(71)
        self.x = torch.randn(2, 6, 4)
        self.y = torch.randn(2, 6, 5)
        self.parts = [[i, torch.randn(2,4), torch.randn(5,2), .5, False] for i in range(2)]
        self.mask = torch.tensor([[1., 1., 0., 0., 0., 0.], [0., 0., 1., 1., 0., 0.]])
        self.pos = [torch.tensor([0,1]), torch.tensor([2,3])]

    def route(self, mask):
        return residual(self.x, self.y.clone(), self.parts, 1, mask, self.pos)

    def test_zero(self):
        self.assertTrue(torch.equal(self.route(self.mask*0), self.y))

    def test_one(self):
        expected = self.y.clone()
        _, down, up, scale, _ = self.parts[0]
        expected[1] += self.x[1] @ (up @ down).T * scale
        mask = self.mask*0
        mask[0] = 1
        torch.testing.assert_close(self.route(mask), expected)

    def test_exchange(self):
        old = self.route(self.mask)
        for item in self.parts:
            item[0] = 1-item[0]
        self.assertFalse(torch.equal(old, self.route(self.mask)))
        torch.testing.assert_close(self.route(self.mask.flip(0)), old)

    def test_exclusive(self):
        old = self.route(self.mask)
        self.parts[0][3] = 1.3
        new = self.route(self.mask)
        self.assertTrue(torch.equal(old[0], new[0]))
        self.assertTrue(torch.equal(old[1,2:], new[1,2:]))
        self.assertFalse(torch.equal(old[1,:2], new[1,:2]))

    def test_order(self):
        old = self.route(self.mask)
        self.x = self.x.reshape(2,1,2,3,4)
        self.y = self.y.reshape(2,1,2,3,5)
        torch.testing.assert_close(old, self.route(self.mask).reshape_as(old))

    def test_text(self):
        old = self.route(self.mask)
        for part in self.parts:
            part[-1] = True
        self.x = self.x.unsqueeze(1)
        self.y = self.y.unsqueeze(1)
        torch.testing.assert_close(old, self.route(self.mask*0).squeeze(1))

    def test_degenerate(self):
        bad = torch.ones(2,96)
        with self.assertRaises(ValueError):
            estimate([(bad,bad)], (8,12), 1)

    def test_shapes(self):
        y, x = torch.meshgrid(torch.arange(12), torch.arange(18), indexing="ij")
        z = torch.stack([torch.exp(-((x-i)**2+(y-6)**2)/10) for i in (4,13)]).flatten(1)
        out, _, _ = estimate([(z,z)], (12,18), 1)
        self.assertTrue(torch.isfinite(out).all() and out.min() >= 0 and out.sum(0).max() <= 1)
        self.assertTrue(out[0,6*18+4]>.9 and out[1,6*18+13]>.9)

    def test_shared(self):
        tok = SimpleNamespace(end_token=1,pad_token=0,tokenize_with_weights=lambda s,**kw:
            [[(ord(c),.8) for c in s]+[(1,1.),(0,1.)]])
        self.assertEqual(locate(tok,"a1,b1",["a1","b1"],"Original"),[[0],[3]])
        with self.assertRaises(ValueError):
            locate(tok,"aa",["a","a"],"Original")
