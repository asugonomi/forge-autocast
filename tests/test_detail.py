import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch

from PIL import Image
import torch

from forge_autocast import detail


class DetailTests(unittest.TestCase):
    def setUp(self):
        self.layout = torch.zeros(2, 8, 16)
        self.layout[0, :, 8:] = 1
        self.layout[1, :, :8] = 1
        self.left = Image.new("L", (160, 80))
        self.left.paste(255, (10, 10, 50, 70))
        self.right = self.left.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        self.cfg = dict(paths=[None, None], ids=["text-A", "text-B"],
                        pair=["A", 0., "red", "B", 0., "blue"],
                        descriptions=["glasses", "hat"], options=[False,2,2,False,False])
        self.opts = Obj(ad_model="anime_face.pt", ad_mask_merge_invert="None")

    def test_match(self):
        labels, _ = detail.match(self.layout, [self.left, self.right])
        self.assertEqual(labels, [1, 0])

    def test_duplicate_and_uncertain(self):
        both = Image.new("L", self.left.size, 255)
        labels, _ = detail.match(self.layout, [self.left, self.left.copy(), self.right, both])
        self.assertEqual(labels, [None, None, 0, None])

    def test_overlapping_heads(self):
        layout = torch.zeros(2, 10, 20)
        layout[0, :, 10:] = 1
        layout[0, :5, :10] = 1
        layout[1] = 1-layout[0]
        a = Image.new("L", (200, 100))
        a.paste(255, (20, 20, 60, 60))
        b = a.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        self.assertEqual(detail.match(layout, [a, b])[0], [1, 0])
        layout[1, 6:] = 0
        self.assertEqual(detail.match(layout, [a, b])[0], [None, 0])

    def test_anzhc_face(self):
        self.opts.ad_model = r"segm\AnzhcFace-v2-768MS-seg.pt"
        self.assertTrue(detail.compatible(self.opts))
        self.opts.ad_model = "AnzhcFace-eyes_only.pt"
        self.assertFalse(detail.compatible(self.opts))
        self.opts.ad_model = "surface.pt"
        self.assertFalse(detail.compatible(self.opts))

    def test_skip(self):
        self.assertFalse(detail.compatible(Obj(ad_model="hand.pt", ad_mask_merge_invert="None")))
        self.assertFalse(detail.compatible(Obj(ad_model="face.pt", ad_mask_merge_invert="Merge")))
        self.assertFalse(detail.compatible(Obj(ad_model="face.pt", ad_mask_merge_invert="None", ad_use_checkpoint=True)))

    def test_positive(self):
        self.assertEqual(detail.positive(self.cfg, "day, blue, red, detailed", 1), "day, detailed, blue, hat")
        self.assertEqual(detail.positive(self.cfg, "day", 0), "day, red, glasses")

    def test_lora(self):
        path = Path("abc.safetensors")
        self.cfg["paths"][1] = path
        self.cfg["pair"][4] = .85
        entry = Obj(name="abc", alias="B", filename=str(path))
        registry = Obj(available_networks={"abc":entry}, available_network_aliases={"B":entry},
                       forbidden_network_aliases=set())
        with patch.dict(sys.modules, networks=registry), patch.object(detail.db, "digest", return_value="text-B"):
            s = "day, <lora:abc:1>"
            self.assertEqual(detail.positive(self.cfg,s,1), "day, blue, hat <lora:B:0.85>")
            self.assertEqual(detail.positive(self.cfg,s,0), "day, red, glasses")

    def test_no_detailer(self):
        job = Obj(scripts=Obj(ordered_scripts=lambda name: []))
        detail.enable(job, self.cfg, self.fail)
        self.assertFalse(hasattr(job, "_aac_detail"))

    def test_job_scope(self):
        opts, masks = self.opts, [self.right, self.left]
        calls = []
        class Runner:
            def ordered_scripts(self, name): return [script]
            def before_process(self, job): calls.append((job.prompt, job.negative_prompt))
            def postprocess_image(self, parent, pp):
                [ad] = self.ordered_scripts("postprocess_image")
                instance = ad.get_i2i_p(parent, opts, None)
                ad.pred_preprocessing(parent, None, opts)
                job = Obj(negative_prompt="old", scripts=instance.scripts, disable_extra_networks=False)
                for mask, prompt in zip(masks, ["detail", "day, detail"]):
                    job.prompt = prompt
                    job.image_mask = mask
                    job.scripts.before_process(job)
        class Script:
            args_from, args_to = 0, 1
            def title(self): return "ADetailer"
            def get_i2i_p(self, p, args, image): return Obj(scripts=runner)
            def pred_preprocessing(self, p, pred, args): return masks
        script, runner = Script(), Runner()
        p = Obj(scripts=runner, all_prompts=["day"], script_args=[True], extra_generation_params={})
        detail.enable(p, self.cfg, self.fail)
        self.cfg["output"]["layout"] = self.layout
        detail.attach(p, p._aac_detail, self.fail)
        p.scripts.postprocess_image(p, None)
        self.assertIs(p.scripts,runner)
        self.assertEqual(vars(script), {})
        self.assertEqual(vars(runner), {})
        self.assertEqual(calls,[("day, detail, red, glasses","old"),("day, detail, blue, hat","old")])
        self.assertEqual(p.extra_generation_params["AutoCast ADetailer"], "A / B")
