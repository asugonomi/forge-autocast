import unittest
import torch
from forge_autocast.regional import parse_lines, texts, project_local, attend, combine


class TestRegions(unittest.TestCase):
    def test_lines(self):
        self.assertEqual(parse_lines("c：white coat\nA: red", 3), ["red", "", "white coat"])
        self.assertEqual(parse_lines("", 2), ["", ""])
        for line in ("Z: other", "A: one\na: two", "blue", "B: ", "A: <lora:bad:1>", "B: AND BREAK"):
            with self.assertRaises(ValueError):
                parse_lines(line, 2)

    def test_long_fields_and_separators(self):
        long = "blue jacket, " * 200 + "gold buttons"
        text = "A: <lora:RED AND BLUE:1>, coat AND hat, BREAK, skirt\nB: " + long
        self.assertEqual(parse_lines(text, allow_lora=True), ["<lora:RED AND BLUE:1>, coat, hat, skirt", long])
        self.assertEqual(parse_lines("A: candy and BREAKFAST, SAND"), ["candy and BREAKFAST, SAND"])

    def test_variable_lengths(self):
        def fn(q, k, v):
            return torch.nn.functional.scaled_dot_product_attention(q, k, v).squeeze(1)
        q = torch.ones(1, 1, 3, 1)
        k = torch.zeros(3, 1, 700, 1)
        v = torch.full_like(k, 999.)
        for j, n in enumerate((512, 700, 550)):
            v[j, :, :n] = j + 1.
        mask = torch.tensor([[1., 0., 0.], [0., 1., 0.]])
        got = attend(fn, q, k, v, (), {}, 0, mask, 512, (700, 550))
        torch.testing.assert_close(got[0, :, 0], torch.tensor([2., 3., 1.]))

    def test_regions(self):
        lines = texts("garden, aa, bb", ["aa", "bb"], ["red", "blue"])
        self.assertEqual(lines, ["garden, aa, red", "garden, bb, blue"])

    def test_independent_kv(self):
        v = torch.ones(4, 1, 3, 1)
        unit = torch.ones(1, 1)
        parts = [[i, unit, unit, i+1, True] for i in range(2)]
        y = torch.zeros_like(v)
        project_local(v, y, parts, [torch.tensor([0]), torch.tensor([1])])
        torch.testing.assert_close(y.flatten(1), torch.tensor([[0.,0,0], [0.,0,0], [1.,0,0], [0.,2,0]]))

    def test_positive_and_background(self):
        masks = torch.tensor([[1.,0.,0.,.25], [0.,1.,0.,.5]])
        base = torch.full((2,4,1), 10.)
        local = torch.tensor([2., 4.])[:,None,None].expand(2,4,1)
        got = combine(base, local, 1, masks)
        torch.testing.assert_close(got[0], torch.full((4,1), 10.))
        torch.testing.assert_close(got[1,:,0], torch.tensor([2.,4.,10.,5.]))

    def test_local_attention_isolation(self):
        def fn(q,k,v):
            return torch.nn.functional.scaled_dot_product_attention(q,k,v).squeeze(1)
        mask = torch.tensor([[1.,0.,0.], [0.,1.,0.]])
        q = torch.ones(2,1,3,1)
        kv = torch.arange(4.).reshape(4,1,1,1)
        out = attend(fn,q,kv,kv,(),{},0,mask)
        torch.testing.assert_close(out[:,:,0], torch.tensor([[2.,3.,0.],[1.,1.,1.]]))


    def test_zero_lora_still_routes_explicit_conditions(self):
        from forge_autocast.engine import Session
        cfg = dict(options=[False, 2, 2, False, False], hits=[[0], [1]],
                   pair=["A", 0., "a", "B", 0., "b"])
        call = Session(None, cfg)
        call.row = 0
        call.mask = torch.eye(2)
        call.local = torch.zeros(2, 1, 2, 3)
        args = (None, torch.ones_like(call.local))
        result, _ = call.cross(0, None, args, dict(transformer_options={}))
        self.assertEqual(result[1].shape[0], 4)
        self.assertTrue(torch.equal(result[1][:2], args[1]))

    def test_duplicate_local_rows_rejected(self):
        x = torch.ones(2,1,3,1)
        with self.assertRaises(ValueError):
            project_local(x, x.clone(), [], [torch.tensor([0]), torch.tensor([1])])
