import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from forge_autocast import faces

BOXES = [[.25,.3,.15,.2],[.75,.3,.14,.18]]
GRID = (16, 24)


def masks(n):
    x = torch.arange(GRID[1])*n//GRID[1]
    return torch.stack([(x==j).float().repeat(GRID[0]) for j in range(n)])


class FaceMasks(unittest.TestCase):
    def test_unique_and_bounded(self):
        for n in (2, 3, 4):
            boxes = [[(i+.5)/n, .34, .12, .16] for i in reversed(range(n))]
            m,d = faces.guided(masks(n), boxes, GRID)
            self.assertEqual(d["face_order"], list(reversed(range(n))))
            self.assertTrue(torch.all(m>=0) and torch.all(m.sum(0)<=1.0001))

    def test_reject_missing_coincident_and_invalid_faces(self):
        for bad in ([], BOXES[:1], [BOXES[0]]*2, [BOXES[0],[.2,.2,-1,.2]],
                    [BOXES[0],[.9,float("nan"),.1,.2]]):
            with self.assertRaises(ValueError):
                faces.guided(masks(2), bad, GRID)

    def test_ambiguous(self):
        with self.assertRaisesRegex(ValueError, "曖昧"):
            faces.guided(torch.full_like(masks(2),.5), BOXES, GRID)

    def test_foreground_face_beats_torso(self):
        old = torch.zeros(2,*GRID)
        old[0,:7] = 1
        old[1,7:] = 1
        result,_ = faces.guided(old.flatten(1),[[.5,.2,.11,.11],[.5,.55,.15,.14]],GRID)
        self.assertGreater(float(result[1].view(*GRID)[8,12]),.9)


class AutoPass(unittest.TestCase):
    def setUp(self):
        self.state = SimpleNamespace(interrupted=False, skipped=False, job_count=1, textinfo="start", nextjob=Mock())
        self.sampler = object()
        self.p = SimpleNamespace(sd_model=object(), sampler=self.sampler, sampler_name="test", extra_generation_params={})
        self.noise = torch.ones(1,1,3,4)
        self.second = Mock(return_value="final")
        self.detector = Mock(return_value=BOXES)

    def generate(self, during_first=None):
        host = SimpleNamespace(shared=SimpleNamespace(state=self.state),
                               sd_samplers=SimpleNamespace(create_sampler=lambda *a: SimpleNamespace(sample=self.second)))

        class Pass:
            def __init__(self, p, cfg):
                self.grid, self.draft_mask = GRID, masks(2)

            def sample(self, fn, *args, **kw):
                return fn(*args,**kw)

        def initial(p, x):
            if during_first:
                during_first(p)
            x.zero_()
            return "draft"

        with patch.dict(sys.modules, modules=host), patch("forge_autocast.engine.Session",Pass), \
                patch.object(faces,"draft_image",return_value="image"), patch.object(faces,"detect",self.detector):
            return faces.automatic(self.p,dict(ids=["a","b"]),initial,(self.p,self.noise),{})

    def test_reuse_noise_and_restore(self):
        self.assertEqual(self.generate(),"final")
        self.assertEqual(self.second.call_count,1)
        self.assertTrue(self.second.call_args.args[1].eq(1).all())
        self.assertIs(self.p.sampler,self.sampler)
        self.assertEqual(self.state.textinfo,"start")

    def test_step_noise_and_first_pass_rng_are_preserved(self):
        original = [torch.Generator().manual_seed(67)]
        self.p.rng = SimpleNamespace(generators=original)
        # Advance first, as Forge does when drawing the initial latent.
        torch.randn(13, generator=original[0])
        draws = []
        def steps(p):
            draws.append([torch.randn(17, generator=p.rng.generators[0]) for _ in range(5)])
            if len(draws) == 1:
                self.after_first = original[0].get_state()

        self.second.side_effect = lambda p, x: steps(p)
        self.generate(steps)
        self.assertEqual(len(draws), 2)
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(*draws)))
        self.assertIs(self.p.rng.generators, original)
        self.assertTrue(torch.equal(original[0].get_state(), self.after_first))

    def test_stateful_streams_and_cancellation(self):
        original = [SimpleNamespace(seed=17, offset=3)]
        self.p.rng = SimpleNamespace(generators=original)
        def first(p):
            p.rng.generators[0].offset += 8
        def retry(p, x):
            self.assertEqual(p.rng.generators[0].offset, 3)
            p.rng.generators[0].offset += 2
            self.state.interrupted = True

        self.second.side_effect = retry
        with self.assertRaisesRegex(RuntimeError, "中断"):
            self.generate(first)
        self.assertIs(self.p.rng.generators, original)
        self.assertEqual(original[0].offset, 11)
        self.assertIs(self.p.sampler, self.sampler)
        self.assertTrue(self.p.do_not_save_samples)

    def test_mismatch(self):
        self.detector.return_value = BOXES[:1]
        self.assertEqual(self.generate(),"draft")
        self.assertEqual(self.state.job_count,1)
        self.second.assert_not_called()

    def test_missing_detector(self):
        self.detector.side_effect = FileNotFoundError()
        self.assertEqual(self.generate(),"draft")
        self.second.assert_not_called()

    def test_retry_error(self):
        original = [torch.Generator().manual_seed(123)]
        self.p.rng = SimpleNamespace(generators=original)
        self.second.side_effect = RuntimeError("failure in sampler")
        with self.assertRaisesRegex(RuntimeError, "failure in sampler"):
            self.generate()
        self.assertIs(self.p.sampler,self.sampler)
        self.assertIs(self.p.rng.generators,original)
        self.assertEqual(self.state.textinfo,"start")

    def test_interrupt_during_detect(self):
        def interrupt(image):
            self.state.interrupted = True
            return []
        self.detector.side_effect = interrupt
        with self.assertRaisesRegex(RuntimeError, "中断"):
            self.generate()
        self.second.assert_not_called()
        self.assertTrue(self.p.do_not_save_samples)
        self.assertEqual(self.state.job_count,1)
