import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from forge_autocast import catalog as db
from forge_autocast.prompt import direct, multiplier
from forge_autocast.regional import alternate, parse_lines, texts
from forge_autocast.routing import estimate, locate


class ExplicitInput(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        files = {}
        for name in ("one", "two", "common", "copy"):
            path = root / (name + ".safetensors")
            path.write_bytes((name if name != "copy" else "one").encode())
            files[name] = SimpleNamespace(name=name, alias=name+"-alias", filename=str(path), hash=db.digest(path))
        self.host = SimpleNamespace(available_networks=files, forbidden_network_aliases={},
                                    available_network_aliases={f.alias:f for f in files.values()})

    def plan(self, lines):
        return direct(parse_lines(lines, allow_lora=True), self.host)

    def test_text(self):
        pair, paths, ids, desc = self.plan("B：blue jacket\nA: red coat, round glasses")
        self.assertEqual(paths, [None, None])
        self.assertEqual(pair[2::3], ["red coat", "blue jacket"])
        self.assertEqual(texts("park", pair[2::3], desc), ["park, red coat, round glasses", "park, blue jacket"])

    def test_bypass(self):
        self.assertIsNone(self.plan(""))
        with self.assertRaises(ValueError):
            self.plan("A: <lora:missing:1>, character")
        self.assertEqual(self.plan("A: <lora:one:0.7>, alpha")[0], ["one", .7, "alpha"])

    def test_validation(self):
        for text in ("B: red", "A: red\nC: yellow",
                     "A: red\nB: blue <lora:missing:1>", "A: red\nB: blue <lora:two:nan>",
                     "A: red\nB: blue <lora:two:1", "A: red\nB: <lora:two><lora:one>, blue",
                     "A: <lora:one>, alpha\nB: <lora:copy>, beta", "A: red\nB: <other:one>, beta"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.plan(text)

    def test_bare_tag_accepts_one_local_trigger(self):
        path = Path(self.host.available_networks["one"].filename)
        path.with_suffix(".json").write_text('{"activation text":"one name"}', encoding="utf8")
        values, paths, ids, descriptions = self.plan("A: <lora:one:.85>\nB: black hair, red jacket")
        self.assertEqual(values[:3], ["one",.85,"one name"])
        self.assertEqual(paths,[path,None])
        self.assertEqual(descriptions,["","red jacket"])
        self.assertEqual(ids[0],db.digest(path))

    def test_bare_tag_does_not_guess_or_inject(self):
        path = Path(self.host.available_networks["one"].filename)
        path.with_suffix(".json").write_text('{"trainedWords":["alice","bob"]}',encoding="utf8")
        self.assertEqual(self.plan("A: <lora:one>\nB: black hair")[0][2::3], ["", "black hair"])
        for bad in ("alpha, red coat","a\nB: x","<lora:other>", "x AND y", " ", "z"*301):
            with self.subTest(bad=bad),patch.object(db,"lookup",return_value=(bad,"")):
                pair, _, _, desc = self.plan("A: <lora:one>\nB: black hair")
                self.assertEqual(texts("garden", pair[2::3], desc), ["garden", "garden, black hair"])

    def test_broken_file_still_rejected(self):
        with self.assertRaisesRegex(ValueError, "読み込めません"):
            self.plan("A: red\nB: <lora:two:1>")

    def test_local_projection_without_trigger(self):
        from forge_autocast.regional import project_local
        x = torch.ones(4, 1, 3, 1)
        y = torch.zeros_like(x)
        parts = [[i, torch.ones(1,1), torch.ones(1,1), i+1, True] for i in (0,1)]
        project_local(x, y, parts, [torch.arange(3)]*2)
        self.assertEqual(y.flatten().tolist(), [0.]*6 + [1.]*3 + [2.]*3)

    def test_empty_trigger(self):
        with patch.object(db, "lookup", return_value=("", "")):
            pair, paths, ids, desc = self.plan("A: <lora:one:0.7>\nB: <lora:two:0.6>")
            self.assertEqual(pair, ["one", .7, "", "two", .6, ""])
            self.assertEqual(texts("park", pair[2::3], desc), ["park", "park"])
            self.assertEqual(len(set(ids)),2)
            self.assertTrue(all(paths))

    def test_identical_descriptions_with_lora(self):
        pair, _, _, desc = self.plan("A: <lora:one>, glasses\nB: <lora:two>, glasses")
        self.assertEqual(pair[2::3], ["",""])
        self.assertEqual(desc, ["glasses","glasses"])

    def test_spatial_fallback(self):
        from forge_autocast.placement import fallback
        masks = fallback((8,16), 2, {}, "cpu").reshape(2,8,16)
        self.assertGreater(masks[0,3,3], .9)
        self.assertGreater(masks[1,3,12], .9)
        rev = fallback((8,16), 2, {"A":[4.25,2.5]}, "cpu").reshape(2,8,16)
        self.assertTrue(torch.allclose(rev, masks.flip(0)))

    def test_order(self):
        pair, paths, _, desc = self.plan("B: <lora:one-alias:.8>, trigger, blue coat\nA: red hair, sweater")
        self.assertEqual(pair, ["A", 0., "red hair", "one-alias", .8, "trigger"])
        self.assertIsNone(paths[0])
        self.assertEqual(paths[1].stem, "one")
        self.assertEqual(desc, ["sweater", "blue coat"])

    def test_mixed_four(self):
        with patch.object(db, "lookup", side_effect=AssertionError), patch.object(db, "read", side_effect=AssertionError):
            pair, paths, ids, desc = self.plan(
                "A: <lora:one:1>, alice, red coat\nB: <lyco:two:.7>, bob\nC: known character\nD: silver hair, glasses")
        self.assertEqual(pair[2::3], ["alice", "bob", "known character", "silver hair"])
        self.assertEqual(desc, ["red coat", "", "", "glasses"])
        self.assertEqual(paths[2:], [None, None])

    def test_common(self):
        _, paths, ids, _ = self.plan("A: <lora:one:1>, alice\nB: brown hair")
        notify = []
        with patch.dict(sys.modules, networks=self.host):
            for name in ("one", "one-alias", "copy", ids[0][:10]):
                result = db.strip_selected("park <lora:common:.3><lora:"+name+":.5>", paths, ids, notify.append)
                self.assertEqual(result, "park <lora:common:.3>")
        self.assertEqual(len(notify), 4)

    def test_shared(self):
        pair, *_ = self.plan("A: smile, black hair, red coat\nB: smile, pink hair, green coat")
        self.assertEqual(pair[2::3], ["black hair", "pink hair"])

    def test_identical_without_lora(self):
        pair, paths, _, desc = self.plan("A: red\nB: Red")
        self.assertFalse(any(paths))
        self.assertEqual(pair[2::3], ["", ""])
        self.assertEqual(texts("park", pair[2::3], desc), ["park, red", "park, Red"])
        self.assertIsNone(alternate(pair, desc, None))

    def test_retry_preserves_traits(self):
        tok = SimpleNamespace(end_token=1, pad_token=0, tokenize_with_weights=lambda s, **kw:
                              [[(w, 1.) for w in s.replace(",", " ").split()]])
        engine = SimpleNamespace(t5_tokenizer=tok, emphasis=SimpleNamespace(name="Original"))
        pair, _, _, desc = self.plan("A: black hair, red coat, smile\nB: long black hair, smile")
        retry, extra = alternate(pair, desc, engine)
        self.assertEqual(pair[2::3], ["black hair", "long black hair"])
        self.assertEqual(retry[2::3], ["red coat", "long black hair"])
        self.assertEqual(extra, ["black hair, smile", "smile"])
        self.assertIsNone(alternate(pair, ["smile", "smile"], engine))

    def test_power(self):
        self.assertEqual(multiplier(":1.2:0.75"), .75)
        self.assertEqual(multiplier(":te=1:unet=-0.4"), -.4)
        for suffix in (":nan",":inf",":.5@.2",":1:2:3"):
            self.assertIsNone(multiplier(suffix))

    def test_punctuation(self):
        tok = SimpleNamespace(end_token=1, pad_token=0, tokenize_with_weights=lambda s, **kw:
                              [[(ord(c),1.) for c in s.replace("),","※")]])
        self.assertEqual(locate(tok,"a),b",["a)","b"],"Original"), [[0],[2]])

    def test_three(self):
        y,x = torch.meshgrid(torch.arange(24),torch.arange(36),indexing="ij")
        q = torch.stack([torch.exp(-((x-i)**2+(y-11)**2)/18) for i in (28,6,17)]).flatten(1)
        out, _, _ = estimate([(q,q)], (24,36), 1)
        self.assertTrue(torch.isfinite(out).all() and out.min()>=0 and out.sum(0).max()<=1.00001)
        for i, peak in enumerate((28,6,17)):
            self.assertTrue(out[i,11*36+peak]>.9)
        with self.assertRaises(ValueError):
            estimate([(q*0,q)], (24,36), 1)

    def test_torso_support(self):
        import torch
        from forge_autocast.routing import estimate
        y, x = torch.meshgrid(torch.arange(32), torch.arange(40), indexing="ij")
        peaks = torch.stack([torch.exp(-((y-7)**2+(x-i)**2)/14) for i in [9,30]]).flatten(1)
        mask, _, details = estimate([(peaks, peaks)], (32,40), 2, True)
        self.assertTrue(details["lateral"])
        self.assertGreater(mask[0, 40*27+9], .88)
        self.assertGreater(mask[1, 40*27+30], .88)
        self.assertLessEqual(float(mask.sum(0).max()), 1.00001)
