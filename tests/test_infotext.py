import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from forge_autocast import catalog as db
from forge_autocast.infotext import decode, record, SETTINGS, REGIONS
from forge_autocast.prompt import MANUAL, DIRECT


class PngInfo(unittest.TestCase):
    def config(self):
        return dict(lines=["alpha", "beta"], raw_lines='A: <lora:alpha:.8>, red / blue, "star"\nB: 青い髪',
                    options=[True, 3, 4, False, False], mode=DIRECT, faces=True)

    def test_explicit(self):
        cfg = self.config()
        recovered = decode(record(cfg))
        self.assertEqual([recovered[i] for i in range(7,12)], cfg["options"])
        self.assertEqual(recovered[14], cfg["raw_lines"])
        self.assertTrue(recovered[15])
        self.assertTrue(recovered[0])

    def test_single_and_marker_only(self):
        solo = dict(self.config(), lines=["red"], raw_lines="A: red", faces=False)
        values = decode(record(solo))
        self.assertEqual(values[14], "A: red")
        self.assertFalse(values[18])
        marker = dict(solo, lines=[""], raw_lines="", points={"A":[1.5, 2.5]})
        values = decode(record(marker))
        self.assertEqual(values[14], "")
        self.assertTrue(values[18])
        self.assertEqual(json.loads(values[19]), marker["points"])
        with self.assertRaises(ValueError):
            decode({SETTINGS: '{"v":1}'})

    def test_refine_and_detail_are_independent(self):
        for refine in (False, True):
            for detail in (False, True):
                cfg = dict(self.config(), refine=refine, detail=detail)
                values = decode(record(cfg))
                self.assertEqual((values[16], values[17]), (refine, detail))

    def test_previous_png_has_controls_off(self):
        values = decode({SETTINGS:'{"v":1}', REGIONS:"A: red hair\nB: blue hair"})
        self.assertFalse(values[16])
        self.assertFalse(values[17])

    def test_manual(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder)/f"{name}.safetensors" for name in ["first", "second"]]
            for file in paths:
                file.write_bytes(file.name.encode())
            cfg = dict(self.config(), mode=MANUAL, raw_lines="B: green jacket", paths=paths,
                       ids=[db.digest(p) for p in paths], pair=["x", 1.0, "red", "y", .4, "blue"])
            params = record(cfg)
            self.assertNotIn(folder, str(params))
            with patch.object(db, "catalog", return_value=dict(zip(["x","y"], paths))):
                self.assertEqual([decode(params)[i] for i in range(1,7)], cfg["pair"])
                paths[0].write_bytes(b"different")
                with self.assertRaises(ValueError):
                    decode(params)

    def test_editor_converts_old_pair_without_choosers(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder)/f"{n}.safetensors" for n in ("first","second")]
            for path in paths:
                path.write_bytes(path.name.encode())
            files = {p.stem:SimpleNamespace(filename=str(p)) for p in paths}
            registry = SimpleNamespace(available_networks=files, available_network_aliases={}, forbidden_network_aliases=set())
            cfg = dict(self.config(), mode=MANUAL, raw_lines="B: green jacket", paths=paths,
                       ids=[db.digest(p) for p in paths], pair=["a",1.,"red","b",.41234567,"blue"])
            with patch.dict("sys.modules", networks=registry),patch.object(db,"catalog",return_value=dict(zip("ab",paths))):
                for extra in (True,False):
                    cfg.update(lines=["","green jacket"] if extra else None)
                    values = decode(record(cfg),editor=True)
                    self.assertEqual(values[12],DIRECT)
                    self.assertFalse(values[13])
                    self.assertEqual(values[14],"A: <lora:first:1>, red\nB: <lora:second:0.41234567>, blue"+
                                     (", green jacket" if extra else ""))
                    self.assertNotIn(folder,values[14])
                files["first"] = files["second"]
                with self.assertRaises(ValueError):
                    decode(record(cfg),editor=True)

    def test_legacy(self):
        values = decode({REGIONS:'A: blue / gray / B: red'})
        self.assertEqual(values[14], 'A: blue / gray\nB: red')
        self.assertEqual(decode({"Steps":"30"}),{0:False})
        self.assertEqual(decode({"Prompt":"words"}),{})
        with self.assertRaises(ValueError):
            decode({REGIONS:"Auto"})

    def test_invalid(self):
        for raw in [[], {"v":2}, {"v":1,"mask":"False"}, {"v":1,"smooth":20}, {"v":1,"step":0},
                    {"v":1,"manual":[1]}, {"v":1,"refine":1}, {"v":1,"detail":"False"}, {"v":True}]:
            with self.assertRaises(ValueError):
                decode({SETTINGS:json.dumps(raw), REGIONS:'A: a\nB: b'})
