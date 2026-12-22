import unittest
import torch

from forge_autocast.parts import fit, CUES, maps


class BodyParts(unittest.TestCase):
    def setUp(self):
        self.grid = (32,40)
        y, x = torch.meshgrid(torch.arange(32),torch.arange(40), indexing='ij')
        def pair(cy, sy):
            return sum(torch.exp(-((x-i)**2/20+(y-cy)**2/sy)) for i in (10,29)).flatten()
        face, hair, coat = pair(10, 10), pair(5,15), pair(23,55)
        signals = torch.zeros(3,len(CUES),y.numel())
        signals[:,:3] = face
        signals[:,3:5] = hair
        signals[:,6:9] = coat
        self.signals = signals
        self.old = torch.stack([(x<20).float(), (x>=20).float()]).flatten(1)
        self.identities = self.old*2-1

    def test_cues(self):
        out, active, info = fit(self.signals, self.old, self.identities, self.grid)
        self.assertTrue(info["applied"])
        self.assertLess(info["heads"][0][0], .35)
        self.assertGreater(info["heads"][1][0], .65)
        for index,y in enumerate((10,5,23)):
            self.assertEqual(int(active[:,y*40+10].argmax()), index)
        self.assertGreaterEqual(out.min(), 0)
        self.assertLessEqual(out.sum(0).max(), 1.00001)
        rev, _, _ = fit(self.signals,self.old.flip(0),self.identities.flip(0),self.grid)
        torch.testing.assert_close(out,rev.flip(0))

    def test_weak(self):
        for values,mask,identity in [(self.signals * 0,self.old,self.identities),
                                    (self.signals,self.old*.0 + .5,self.identities*0)]:
            result, _, info = fit(values, mask, identity, self.grid)
            self.assertFalse(info["applied"])
            self.assertIs(result,mask)

    def test_probing(self):
        q = torch.randn(3,120,8)
        k = torch.randn(3,40,8)
        weights = torch.eye(40)[:len(CUES)]
        response = maps(q, k, weights)
        self.assertEqual(response.shape,(len(CUES),120))
        self.assertTrue(response.isfinite().all())
