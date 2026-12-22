import unittest
from types import SimpleNamespace as Obj
from unittest.mock import patch

import torch
from forge_autocast import hires


class HiresTests(unittest.TestCase):
    def setUp(self):
        self.p = Obj(all_hr_prompts=["prompt"], hr_additional_modules=["Use same choices"])
        self.mask = torch.zeros(2, 9, 6)
        self.mask[0, 1:8, :3] = 1.
        self.mask[1, 1:8, 3:] = 1.

    def test_grid_and_background(self):
        result = hires.resize(self.mask, (18, 13)).view(2, 18, 13)
        self.assertEqual(result.shape, (2, 18, 13))
        self.assertTrue(torch.all(result[:, 0] == 0))
        self.assertTrue(torch.all(result.sum(0) <= 1.0001))
        self.assertEqual(result[0, 5, 2], 1.)
        self.assertEqual(result[1, 5, 12], 1.)

    def test_crop(self):
        up = hires.resize(self.mask, (18, 12)).view(2, 18, 12)
        cropped = hires.resize(self.mask, (14, 10), (8, 4)).view(2, 14, 10)
        self.assertTrue(torch.allclose(cropped, up[:, 2:-2, 1:-1], atol=1e-5))

    def test_invalid(self):
        for mask in (torch.zeros_like(self.mask), self.mask * float("inf"), self.mask[0]):
            with self.assertRaises(ValueError):
                hires.resize(mask, (20, 16))

    def test_duplicates(self):
        hires.prepare(self.p, "prompt", "clean", [1,2], ["a","b"], self.fail)
        self.assertEqual(self.p.all_hr_prompts, ["clean"])
        self.p.all_hr_prompts = ["prompt2"]
        with patch.object(hires.db,"strip_selected", return_value="clean2") as fn:
            hires.prepare(self.p,"prompt","clean",[1,2],["a","b"],self.fail)
            fn.assert_called_once()
            self.assertEqual(self.p.all_hr_prompts, ["clean2"])

    def test_omitted_modules_keep_first_pass(self):
        self.p.hr_additional_modules = None
        hires.prepare(self.p, "prompt", "clean", [], [], self.fail)
        self.assertEqual(self.p.hr_additional_modules, ["Use same choices"])

    def test_incompatible(self):
        for data in [dict(firstpass_image=True), dict(hr_checkpoint_name="new"),
                     dict(hr_additional_modules=[]), dict(hr_additional_modules=["change"]), dict(all_hr_prompts=[])]:
            with self.assertRaises(ValueError):
                p = Obj(**{**vars(self.p), **data})
                hires.prepare(p, "prompt", "clean", [], [], self.fail)

    def test_gallery(self):
        from PIL import Image
        first = Image.new("RGB", (48, 72), "red")
        second = Image.new("RGB", (48, 72), "blue")
        cfg = dict(ids=["A","B"], pair=["",0,"red","",0,"blue"],
                   descriptions=["hat","glasses"], points={"A":[1,2]})
        identity = hires.signature(cfg)
        hires.remember(first, identity, self.mask)
        hires.remember(second, identity, self.mask.flip(0))
        self.assertIs(hires.restore(first.copy(), identity), self.mask)
        self.assertTrue(torch.equal(hires.restore(second, identity), self.mask.flip(0)))
        cfg["descriptions"].reverse()
        with self.assertRaises(ValueError):
            hires.restore(first, hires.signature(cfg))
        with self.assertRaises(ValueError):
            hires.restore(first.resize((72,48)), identity)
        self.p.firstpass_image = first
        hires.prepare(self.p, "prompt", "clean", [], [], self.fail)
        self.assertEqual(self.p.all_hr_prompts, ["clean"])

    def test_gallery_limit(self):
        from PIL import Image
        from collections import OrderedDict
        with patch.object(hires, "_recent", OrderedDict()):
            for i in range(33):
                hires.remember(Image.new("RGB", (8,8), (i,0,0)), (), self.mask)
            with self.assertRaises(ValueError):
                hires.restore(Image.new("RGB", (8,8)), ())
            self.assertEqual(len(hires._recent),32)
