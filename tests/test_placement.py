"""Coarse placement is additive. Existing prompts retain their automatic mode."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from forge_autocast import catalog, detail, placement
from forge_autocast.infotext import decode, record, SETTINGS, REGIONS
from forge_autocast.prompt import direct, DIRECT, MANUAL
from forge_autocast.routing import evidence


class PointInputs(unittest.TestCase):
    def test_blank(self):
        for raw in ("", "{}", {}, None):
            self.assertEqual(placement.parse(raw, 3), {})

    def test_partial(self):
        raw = '{"A":[1,5],"C":[3,2,"item"]}'
        self.assertEqual(placement.parse(raw, 3), json.loads(raw))
        self.assertEqual(placement.item_ids(placement.parse(raw, 3)), {2})

    def test_invalid(self):
        for raw in ('not-json', 'null', '[]', '{"A":[2,1],"A":[2,2]}', '{"A":[2,1],"B":[2,1,"item"]}',
                    {"A":[0,2]}, {"A":[6,2]}, {"A":[True,2]}, {"A":[2,"1.0"]}, {"A":["3",2]},
                    {"A":[3]}, {"A":[1,1,"Item"]}, {"A":[1,3,"item",0]}, {"A":None},
                    {"a":[3,3]}, {"B":[1,2],"C":[4,5]}, {"../":[1,2]}, " "*2049):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                placement.parse(raw, 2)

    def test_free_positions_and_bad_values(self):
        self.assertEqual(placement.parse({"A":[.5,5.5],"B":[2.1,1.]},2), {"A":[.5,5.5],"B":[2.1,1]})
        for v in (-1, 0, .4999, 5.5001, float("nan"), float("inf"), True, None, "0.5"):
            with self.subTest(v=v), self.assertRaises(ValueError):
                placement.parse({"A":[2,v]},1)
        with self.assertRaises(ValueError):
            placement.parse({"A":[2.125,1], "B":[2.1253,1]},2)
        self.assertEqual(len(placement.parse({"A":[2.1,1.5],"B":[2.2,1.5]},2)),2)

    def test_free_position_png(self):
        pts = {"A":[1.675,1.94], "B":[4.01,4.975,"item"]}
        cfg = dict(options=[True,2,2,True,False], mode=DIRECT, faces=False, lines=["red coat","black cat"],
                   raw_lines="A: red coat\nB: black cat", points=pts)
        values = decode(record(cfg))
        self.assertEqual(json.loads(values[19]), pts)
        self.assertEqual(placement.item_ids(placement.parse(values[19],2)),{1})

    def test_single_with_or_without_marker(self):
        result = direct(["white cat, sitting"], placed=True)
        self.assertEqual(result, direct(["white cat, sitting"]))
        self.assertEqual(result[0][2], "white cat")
        self.assertEqual(result[3], ["sitting"])
        self.assertIsNone(direct([], placed=True))
        self.assertEqual(direct([""], placed=True)[3], [""])
        with self.assertRaises(ValueError):
            direct([""])
        with self.assertRaises(ValueError):
            direct(["", "blue"], placed=True)

    def test_png(self):
        cfg = dict(options=[False,2,2,True,False], mode=DIRECT, faces=False, lines=["white cat"],
                   raw_lines="A: white cat, sitting", points={"A":[3,4,"item"]})
        values = decode(record(cfg))
        self.assertTrue(values[18])
        self.assertEqual(json.loads(values[19]), cfg["points"])
        self.assertEqual(values[14], cfg["raw_lines"])

    def test_png_manual_no_extra(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder)/(key+".safetensors") for key in "ab"]
            for p in paths:
                p.write_bytes(p.name.encode())
            cfg = dict(options=[False,2,2,False,False], mode=MANUAL, faces=False, lines=None,
                       raw_lines="", paths=paths, pair=["a", .8, "one", "b", 1., "two"],
                       ids=[catalog.digest(p) for p in paths], points={"B":[2,1]})
            with patch.object(catalog, "catalog", return_value=dict(zip("ab",paths))):
                values = decode(record(cfg))
                self.assertTrue(values[18])
                self.assertFalse(values[13])
                self.assertEqual(json.loads(values[19]), cfg["points"])

    def test_old_png(self):
        values = decode({REGIONS:"A: red hair\nB: blue hair"})
        self.assertEqual((values[18], values[19]), (False, ""))

    def test_broken_png(self):
        for points in ('{"A":[0,1]}','{"A":[3,3],"A":[4,5]}','{"C":[4,5]}','{"B":[3,1,"path"]}'):
            with self.assertRaises(ValueError):
                decode({SETTINGS:'{"v":1,"points":'+points+'}', REGIONS:"A: red hair\nB: blue hair"})

    def test_one_face(self):
        image = Image.new("L", (32,32), 255)
        layout = torch.ones(1,8,8)
        self.assertEqual(detail.match(layout, [image])[0], [0])
        self.assertEqual(detail.match(layout, [image,image])[0], [None,None])
        self.assertEqual(detail.match(layout*.1, [image])[0], [None])


class PointMasks(unittest.TestCase):
    grid = (25, 35)

    def maps(self, count):
        signals = torch.zeros(count, self.grid[0]*self.grid[1])
        return [(signals, signals.clone())]

    def layout(self, points, n=None):
        mask, _, info = placement.layout(self.maps(n or len(points)), self.grid, 2, points)
        self.assertTrue(torch.isfinite(mask).all())
        self.assertGreaterEqual(mask.min(), 0.)
        self.assertLessEqual(mask.sum(0).max(), 1.0001)
        return mask.reshape(-1,*self.grid), info

    def test_steer(self):
        result = placement.steer({"B":[5,1],"C":[1,5,"item"]}, self.grid, "cpu")
        self.assertEqual(set(result), {1,2})
        self.assertEqual(int(result[1].argmax()), 2*35+31)
        self.assertEqual(int(result[2].argmax()), 22*35+3)

    def test_every_cell_across_aspect_ratios(self):
        # The point refers to the center of a cell, including the outer rows.
        points = {chr(65+i): [i%5+1, i//5+1] + (["item"] if i%2 else [])
                  for i in range(25)}
        self.assertEqual(placement.parse(json.dumps(points), 25), points)
        for h, w in ((45, 35), (35, 35), (35, 45)):
            maps = placement.steer(points, (h, w), "cpu")
            for i, field in maps.items():
                row, col = divmod(int(field.argmax()), w)
                self.assertEqual(row, (i//5*2+1)*h//10)
                self.assertEqual(col, (i%5*2+1)*w//10)

    def test_drag_coordinates_do_not_snap(self):
        for h,w in ((50,50),(50,100),(100,50)):
            points = {"A":[1.725,1.915], "B":[4.185,3.725,"item"]}
            targets = [(0.245,0.283),(0.737,0.645)]
            fields = placement.steer(points,(h,w),"cpu")
            for i,(x,y) in enumerate(targets):
                self.assertEqual(divmod(int(fields[i].argmax()),w),(int(y*h),int(x*w)))
            neutral = torch.zeros(2,h*w)
            mask,_,stats = placement.layout([(neutral,neutral)],(h,w),2,points)
            torch.testing.assert_close(torch.tensor(stats["centers_xy"]),torch.tensor(targets))
            self.assertLessEqual(mask.sum(0).max(),1.0001)
            self.assertGreater(mask.min().item(),-1e-6)

    def test_subcell_movement_changes_ownership(self):
        a,_ = self.layout({"A":[1.74,1.87],"B":[4,2]})
        b,_ = self.layout({"A":[2.25,2.14],"B":[4,2]})
        self.assertGreater((a-b).abs().max().item(),.1)
        self.assertFalse(placement.stacked({"A":[1.74,1.87],"B":[4,1.91]}))
        self.assertTrue(placement.stacked({"A":[1.74,1.87],"B":[4,3.1]}))

    def test_columns_accept_fractional_drag(self):
        pts = {"A":[1.92,1.93],"B":[4.21,2.08],"C":[3.1,4.09]}
        self.assertEqual(placement._columns(pts,[(.50,.30),(.70,.30),(.30,.30)]),[2,1,0])
        pts["B"]=[3.37,2.1]
        self.assertIsNone(placement._columns(pts,[(.50,.30),(.70,.30),(.30,.30)]))

    def test_mixed_item_first(self):
        pts = {"A": [1,4,"item"], "B": [2,2], "C": [4,2]}
        mask, _ = self.layout(pts)
        self.assertEqual(mask[:,[17,7,7],[3,10,24]].argmax(0).tolist(), [0,1,2])
        changed, info = placement.follow(None, mask.flatten(1), self.grid, pts)
        self.assertFalse(info["applied"])
        torch.testing.assert_close(changed, mask.flatten(1))

    def test_nonfinite_evidence(self):
        data = self.maps(2)
        data[0][0][1,25] = float("nan")
        with self.assertRaises(ValueError):
            placement.layout(data, self.grid, 1, {"A":[2,2],"B":[4,2]})

    def test_swap(self):
        a, _ = self.layout({"A":[2,2],"B":[4,2]})
        b, _ = self.layout({"B":[2,2],"A":[4,2]})
        torch.testing.assert_close(a, b.flip(0))
        self.assertGreater(a[0,7,10], .9)
        self.assertLess(a[0,7,24], .1)
        self.assertGreater(a[0,12,17], 0.)
        self.assertGreater(a[1,12,17], 0.)

    def test_vertical(self):
        mask, _ = self.layout({"A":[3,1],"B":[3,4]})
        self.assertGreater(mask[0,2,17], .8)
        self.assertGreater(mask[1,17,17], .8)

    def test_four(self):
        mask, _ = self.layout({"A":[2,2],"B":[4,2],"C":[2,4],"D":[4,4]})
        self.assertEqual(mask[:,[7,7,17,17],[10,24,10,24]].argmax(0).tolist(), [0,1,2,3])

    def test_partial_follows_response(self):
        data = self.maps(2)
        data[0][0][1].reshape(*self.grid)[8:13,25:30] = 1.
        _, _, stats = placement.layout(data, self.grid, 1, {"A":[2,2]})
        self.assertGreater(stats["centers_xy"][1][0], .65)
        self.assertLess(stats["centers_xy"][0][0], .35)

    def test_object_is_compact(self):
        mask, _ = self.layout({"A":[3,2,"item"]})
        self.assertGreater(mask[0,7,17], .9)
        self.assertLess(mask[0,23,17], .1)
        people, _ = self.layout({"A":[3,2]})
        self.assertGreater(people[0,23,17], mask[0,23,17])

    def test_single_evidence(self):
        q, k = torch.ones(2,25,4), torch.ones(2,6,4)
        maps = evidence(q, k, torch.ones(25,4), [torch.tensor([2])])
        self.assertTrue(all(torch.isfinite(group).all() for group in maps))

    def test_no_cues(self):
        with self.assertRaises(ValueError):
            placement.layout([], self.grid, 2, {"A":[2,2]})

    def test_initial_tag_prior(self):
        pts = {"A":[2,2],"B":[4,2]}
        mask, _ = self.layout(pts)
        start = placement.initial(self.grid, pts, "cpu")
        torch.testing.assert_close(start, mask.flatten(1))

    def test_single_direction(self):
        shape = (20,32)
        x = torch.zeros(16,1,*shape)
        x[:, :, 9:11, 14:18] = 1.
        velocity = torch.zeros_like(x)
        def center(cell):
            field = placement.single_field(cell,shape,"cpu")
            self.assertTrue(field.abs().max() <= 1.)
            v = placement.guide_single(x,velocity,torch.tensor(.7),field,1.)
            image = (x-.7*v).mean((0,1))
            return image.sum(0) @ torch.arange(32.) / image.sum()
        self.assertLess(center([2,3]),15.)
        self.assertGreater(center([4,3]),16.)
        self.assertEqual(float(velocity.abs().max()),0.)

    def test_single_identity_and_shape(self):
        shape = (32,20)
        x = torch.ones(16,1,*shape)
        v = torch.zeros_like(x)
        xy = placement.single_field([3,3],shape,"cpu")
        torch.testing.assert_close(placement.guide_single(x,v,torch.tensor(.5),xy,1.),v)
        with self.assertRaises(ValueError):
            placement.guide_single(x[0],v,torch.tensor(.6),xy,.65)

    def test_stacked_refine_only_when_on(self):
        from types import SimpleNamespace
        from forge_autocast.engine import Session
        pts = {"A":[2,2],"B":[4,4]}
        cfg = dict(points=pts, paths=[None,None], hits=[[1],[2]], options=[False,2,2,False,False])
        step = SimpleNamespace(steps=30)
        self.assertFalse(Session(step,cfg).checkpoints)
        self.assertEqual(Session(step,dict(cfg,refine=True)).checkpoints,{7})
        self.assertFalse(Session(step,dict(cfg,refine=True,points={"A":[2,2]})).stacked)
        self.assertFalse(Session(step,dict(cfg,refine=True,points={"A":[2,2],"B":[4,4,"item"]})).stacked)

    def test_head_assignment(self):
        points = {"A":[2,2],"B":[4,4]}
        baseline = placement.initial(self.grid,points,"cpu")
        cues = torch.zeros(1,14,*self.grid)
        for y,x in [(8,11),(16,23)]:
            cues[0,:3,y-1:y+2,x-1:x+2] = 1.
        result, info = placement.follow(cues.flatten(2),baseline,self.grid,points)
        self.assertTrue(info["applied"])
        self.assertTrue(torch.isfinite(result).all())
        self.assertLessEqual(result.sum(0).max(),1.0001)
        swapped, _ = placement.follow(cues.flatten(2),baseline.flip(0),self.grid,
                                        {"A":[4,4],"B":[2,2]})
        torch.testing.assert_close(result,swapped.flip(0))
        for signal in (cues*0, cues.clone().fill_(float("nan"))):
            unchanged, info = placement.follow(signal.flatten(2),baseline,self.grid,points)
            self.assertFalse(info["applied"])
            torch.testing.assert_close(unchanged,baseline)

    def test_one_head_per_column_when_group_flattens(self):
        pts = {"A":[2,2],"B":[4,2],"C":[3,4]}
        coords = [(.50,.30),(.70,.30),(.30,.30)]
        self.assertEqual(placement._columns(pts, coords), [2,1,0])
        grid = (35,35)
        base = placement.initial(grid, pts, "cpu")
        cues = torch.zeros(1,14,*grid)
        for x in (10,17,24):
            cues[0,:3,9:12,x-1:x+2] = 1.
        updated, info = placement.follow(cues.flatten(2), base, grid, pts)
        self.assertTrue(info.get("by_column"))
        owner = updated.view(3,*grid).argmax(0)
        self.assertEqual(owner[10,[10,17,24]].tolist(), [0,2,1])
        self.assertLessEqual(updated.sum(0).max(),1.0001)

    def test_row_keeps_left_to_right_order(self):
        grid = (56,56)
        pts = {"A":[2,2],"B":[4,2],"C":[3,4]}
        base = placement.initial(grid, pts, "cpu")
        cues = torch.zeros(1,14,*grid)
        # The right face is also the lowest face. It is still in column 4.
        for x,y in [(12,25),(26,17),(41,27)]:
            cues[0,:3,y-1:y+2,x-1:x+2] = 1.
        result, info = placement.follow(cues.flatten(2), base, grid, pts)
        self.assertTrue(info.get("by_column"))
        ids = result.view(3,*grid).argmax(0)
        self.assertEqual(ids[[25,17,27],[12,26,41]].tolist(), [0,2,1])

    def test_reject_unreliable_columns(self):
        pts = {"A":[2,2],"B":[4,2],"C":[3,4]}
        row = [(.5,.3),(.7,.3),(.3,.3)]
        for wrong in ([ (.3,.3),(.7,.3),(.37,.35) ],
                      [ (.5,.3),(.9,.3),(.3,.3) ],
                      [ (.5,.3),(.7,.61),(.3,.3) ],
                      [ (.5,.15),(.7,.3),(.3,.3) ]):
            self.assertIsNone(placement._columns(pts, wrong))
        self.assertIsNone(placement._columns(dict(pts, C=[2,4]), row))
        self.assertIsNone(placement._columns(dict(pts, C=[3,3]), row))

    def test_ambiguous_heads_keep_positions(self):
        points = {"A":[2,2],"B":[4,4]}
        # Identical distance from the requested diagonal in a square grid.
        square = (25,25)
        base = placement.initial(square, points, "cpu")
        signal = torch.zeros(1,14,*square)
        for y,x in [(7,17),(17,7)]:
            signal[0,:3,y-1:y+2,x-1:x+2] = 1.
        result, info = placement.follow(signal.flatten(2), base, square, points)
        self.assertFalse(info["applied"])
        self.assertEqual(info["reason"], "ambiguous")
        torch.testing.assert_close(result, base)

    def test_only_positive_single_row(self):
        from types import SimpleNamespace
        from forge_autocast.engine import Session
        p = SimpleNamespace(steps=30, cfg_scale=4.5)
        cfg = dict(points={"A":[2,3]}, paths=[None], hits=[[1]], options=[False,2,2,False,False])
        session = Session(p,cfg)
        session.time_scale = 1.
        x = torch.zeros(2,16,1,24,32)
        x[...,8:14,10:17] = 1.
        velocity = torch.ones_like(x)
        inputs = (x,torch.ones(2))
        session.step,session.row = 0,1
        edited = session.shift_single(None,inputs,velocity)
        torch.testing.assert_close(edited[0],velocity[0])
        self.assertFalse(torch.equal(edited[1],velocity[1]))
        self.assertTrue(torch.all(velocity==1.))
        session.row = None
        self.assertIsNone(session.shift_single(None,inputs,velocity))
        session.step,session.row = 23,0
        self.assertIsNone(session.shift_single(None,inputs,velocity))
