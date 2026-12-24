import base64
import io
import json
import unittest
from unittest.mock import patch

import torch
from PIL import Image

from forge_autocast import hires, infotext
from forge_autocast.references import decode, gates, route
from forge_autocast.prompt import direct


def picture(color="green"):
    fp = io.BytesIO()
    Image.new("RGB", (40, 60), color).save(fp, format="PNG")
    return base64.b64encode(fp.getvalue()).decode()


def payload(**people):
    return json.dumps(dict(v=1, people=people))


def exact(q, k, v):
    scores = q @ k.transpose(-1, -2) / q.shape[-1]**.5
    return scores.softmax(-1) @ v, scores.logsumexp(-1, keepdim=True)


class References(unittest.TestCase):
    def test_reject(self):
        for raw in ["pending", "reselect", "{}", "file://x", payload(A={"image": "../a"}),
                    payload(A={"image": "https://example.org"}), payload(E={"image": picture()}),
                    payload(A={"image":picture(), "strength":float("nan")}),
                    payload(A={"image":picture(), "id":"a"}, B={"image":picture(), "id":"a"}),
                    '{"v":1,"people":{"A":{},"A":{}}}', payload(A={"image":picture(), "strength":-1})]:
            with self.subTest(raw=raw[:25]), self.assertRaises(ValueError):
                decode(raw)

    def test_modes_and_png_round_trip(self):
        precision, rows = decode(payload(
            A={"image": picture(), "id": "omitted", "strength": .7},
            B={"image": picture(), "mode": "Style", "strength": 1.25},
            C={"image": picture(), "mode": "character"}))
        self.assertEqual([r.mode for r in rows], ["char", "style", "char"])
        label = infotext.reference_record(precision, rows)
        self.assertEqual(label, "bf16 ABC style=B strength=0.7/1.25/1.0")
        meta = {infotext.SETTINGS: '{"v":1}', "AutoCast SnapRef": label}
        self.assertEqual(infotext.reference_settings(meta).groups(), ("bf16","ABC","B",None,"0.7/1.25/1.0"))
        self.assertEqual(infotext.decode(meta)[14], "A: ,\nB: ,\nC: ,")
        self.assertNotIn("omitted", label)
        for bad in ("fp8 AA", "fp8 AB style=AA", "fp8 AB style=C", "bf16 AB strength=1", "bf16 A strength=2.1",
                    "bf16 A strength=0", "bf16 A strength=1e900", "fp8 B strength=../"):
            self.assertIsNone(infotext.reference_settings({"AutoCast SnapRef": bad}))
        for mode in (1, False, "mix", "unknown", None):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                decode(payload(A={"image":picture(), "mode":mode}))

    def test_character_and_style_is_one_reference(self):
        for mode in ("cs", "both", "Character & Style", "CS"):
            with self.subTest(mode=mode):
                precision, rows = decode(payload(A={"image":picture(), "mode":mode, "strength":.8}))
                self.assertEqual([(r.index, r.mode, r.weight) for r in rows], [(0, "cs", .8)])
                label = infotext.reference_record(precision, rows)
                self.assertEqual(label, "bf16 A cs=A strength=0.8")
                fields = infotext.decode({infotext.SETTINGS:'{"v":1}', "AutoCast SnapRef":label})
                self.assertEqual(fields[14], "A: ,")
                self.assertFalse(fields[18])
                self.assertNotIn(20, fields)

    def test_combined_mode_preserves_per_person_assignments(self):
        data = json.loads(payload(
            D={"image":picture(), "mode":"cs", "strength":1.2},
            A={"image":picture(), "mode":"cs", "strength":.65},
            B={"image":picture(), "mode":"style"},
            C={"image":picture()}))
        data["precision"] = "fp8"
        precision, rows = decode(json.dumps(data))
        self.assertEqual([r.mode for r in rows], ["cs", "style", "char", "cs"])
        label = infotext.reference_record(precision, rows)
        self.assertEqual(label, "fp8 ABCD style=B cs=AD strength=0.65/1.0/1.0/1.2")
        match = infotext.reference_settings({"AutoCast SnapRef":label})
        self.assertEqual((match["style"], match["cs"]), ("B", "AD"))
        self.assertEqual(match["strength"].split("/"), ["0.65","1.0","1.0","1.2"])

    def test_invalid_combined_assignments(self):
        for label in ("fp8 A cs=B", "bf16 AB cs=BB", "bf16 AB style=A cs=A",
                      "bf16 A cs=A cs=A", "bf16 AB cs=A strength=1"):
            with self.subTest(label=label):
                self.assertIsNone(infotext.reference_settings({"AutoCast SnapRef":label}))

    def test_single_reference_without_point(self):
        meta = {infotext.SETTINGS: '{"v":1}', "AutoCast SnapRef": "fp8 A style=A"}
        fields = infotext.decode(meta)
        self.assertEqual(fields[14], "A: ,")
        self.assertFalse(fields[18])
        with self.assertRaises(ValueError):
            direct([","], placed=True)
        self.assertEqual(direct([","], referenced={0})[0][2], "")

    def test_large_source_downsample_and_orientation(self):
        buf = io.BytesIO()
        im = Image.new("RGB", (5100, 2040), "blue")
        exif = Image.Exif()
        exif[274] = 6
        im.save(buf, "JPEG", exif=exif)
        _, rows = decode(payload(A={"image": base64.b64encode(buf.getvalue()).decode()}))
        result = rows[0].image
        self.assertAlmostEqual(result.width/result.height, .4, places=2)
        self.assertLessEqual(max(result.size), 2048)
        self.assertEqual(result.mode, "RGB")

    def test_large_file_and_small_reference(self):
        buf = io.BytesIO()
        Image.new("RGB", (1536, 1024)).save(buf, "PNG", compress_level=0)
        self.assertGreater(len(buf.getvalue()), 4 * 1024**2)
        _, rows = decode(payload(A={"image": base64.b64encode(buf.getvalue()).decode()}))
        result = rows[0].image
        self.assertLess(result.width, 1536)
        self.assertAlmostEqual(result.width/result.height, 1.5, places=2)
        buf = io.BytesIO()
        Image.new("RGB", (24, 32)).save(buf, "PNG")
        _, rows = decode(payload(A={"image": base64.b64encode(buf.getvalue()).decode()}))
        self.assertEqual(rows[0].image.size, (24,32))

    def test_reject_animation(self):
        buf = io.BytesIO()
        im = Image.new("RGB", (80, 80))
        im.save(buf, "PNG", save_all=True, append_images=[Image.new("RGB", im.size, "red")])
        with self.assertRaises(ValueError):
            decode(payload(A={"image": base64.b64encode(buf.getvalue()).decode()}))

    def test_zero_skips_decode(self):
        with patch("PIL.Image.open", side_effect=AssertionError):
            self.assertEqual(decode(payload(A={"strength":0})), ("bf16", []))
            self.assertEqual(decode(payload(A={"strength":0, "mode":"cs"})), ("bf16", []))

    def test_mixed_input(self):
        _, rows = decode(payload(C={"image":picture(),"id":"one"}, A={"image":picture(),"id":"two"}))
        self.assertEqual([(r.index,r.uid) for r in rows], [(0,"two"), (2,"one")])
        fields = ["","red coat",""]
        self.assertEqual(direct(fields, referenced={0,2})[0][2::3], ["","red coat",""])
        with self.assertRaises(ValueError):
            direct(fields, referenced={0})

    def test_gallery_identity(self):
        cfg = dict(ids=[], pair=[], descriptions=[], points={})
        def identity(color):
            return hires.signature(dict(cfg, refs=decode(payload(A={"image":picture(color)}))))
        self.assertEqual(identity("red"),identity("red"))
        self.assertNotEqual(identity("blue"),identity("red"))
        self.assertNotEqual(identity("blue"),hires.signature(cfg))
        style = decode(payload(A={"image":picture("blue"), "mode":"style"}))
        self.assertNotEqual(identity("blue"), hires.signature(dict(cfg, refs=style)))
        combined = decode(payload(A={"image":picture("blue"), "mode":"cs"}))
        both_key = hires.signature(dict(cfg, refs=combined))
        self.assertNotEqual(identity("blue"), both_key)
        self.assertNotEqual(hires.signature(dict(cfg, refs=style)), both_key)

    def test_reselect(self):
        info = {"AutoCast Settings":json.dumps({"v":1, "points":{"A":[1,2],"B":[4,2]}}),
                "AutoCast SnapRef":"bf16 AB"}
        self.assertEqual(infotext.decode(info)[14], "A: ,\nB: ,")
        self.assertNotIn(20, infotext.decode(info))

    def test_isolation(self):
        rng = torch.Generator().manual_seed(5)
        for n in (2,3,4):
            count = n+2
            mask = torch.zeros(n,count)
            mask[:,:n] = torch.eye(n)
            mask[:2,n] = .5
            gate = gates(mask,list(range(n)),count)
            sizes = list(range(1,n+1))
            q,k,v = torch.randn(3,2,count,2,4,generator=rng)
            keys,vals = torch.randn(2,1,sum(sizes),2,4,generator=rng)
            def run():
                return route(q,k,v,(keys,vals),sizes,[0.]*n,gate,1,exact)
            base = exact(*(t.transpose(1,2) for t in (q,k,v)))[0].transpose(1,2).flatten(2)
            out = run()
            self.assertTrue(torch.equal(out[0],base[0]))
            self.assertTrue(torch.equal(out[:,n:],base[:,n:]))
            expected = exact(q[1:2].transpose(1,2),torch.cat((k[1:2],keys[:,:1]),1).transpose(1,2),
                             torch.cat((v[1:2],vals[:,:1]),1).transpose(1,2))[0]
            torch.testing.assert_close(out[1,0],expected[0,:,0].flatten())
            vals[:,0] += 3
            changed = run()
            self.assertTrue(torch.equal(changed[:,1:],out[:,1:]))
            self.assertFalse(torch.equal(changed[1,0],out[1,0]))
            with self.assertRaises(ValueError):
                route(q,k,v,(keys[:,:-1],vals),sizes,[0.]*n,gate,1,exact)

    def test_empty_or_invalid_mask(self):
        for mask in (torch.zeros(2,3), torch.full((2,3),float("nan")), torch.eye(2)):
            with self.assertRaises(ValueError):
                gates(mask,[0,1],3)

    def test_placement_tracks_reference_not_caption(self):
        from forge_autocast.placement import fallback
        for n in (2, 3, 4):
            pts = {chr(65+i): [.5 + 5*(i+.5)/n, 2.25] for i in range(n)}
            def peaks():
                mask = fallback((56,72), n, pts, "cpu")
                return (gates(mask, list(range(n)), 56*72).argmax(1) % 72).tolist()
            original = peaks()
            pts["A"], pts["B"] = pts["B"], pts["A"]
            self.assertEqual(peaks(), [original[1],original[0],*original[2:]])

    def test_overlap_abstains(self):
        result = gates(torch.tensor([[1.,.8,.5,0.,.1],[0.,.2,.5,1.,.1]]), [1,0], 5)
        torch.testing.assert_close(result, torch.tensor([[0.,0.,0.,1.,0.],[1.,.6,0.,0.,0.]]))

    def test_wrong_adapter(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from forge_autocast.snap_bridge import verify
        with TemporaryDirectory() as folder:
            f = Path(folder) / "snapref_v3.safetensors"
            f.write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                verify(f, 5, 0)
