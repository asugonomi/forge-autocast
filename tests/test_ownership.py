import unittest

import torch

from forge_autocast.routing import estimate


class OwnershipTests(unittest.TestCase):
    grid = (32, 40)

    def peak(self, row, col, width):
        y, x = torch.meshgrid(*(torch.arange(n) for n in self.grid), indexing="ij")
        return torch.exp(-((x-col)**2+(y-row)**2)/width)

    def masks(self, words, features):
        pair = torch.stack(words).flatten(1), torch.stack(features).flatten(1)
        masks, _, info = estimate([pair], self.grid, 1)
        self.assertTrue(torch.isfinite(masks).all())
        self.assertGreaterEqual(masks.min().item(), 0.)
        self.assertLessEqual(masks.sum(0).max().item(), 1.00001)
        return masks.reshape(len(words), *self.grid), info

    def test_shared_heads_do_not_split_by_height(self):
        left, right = (self.peak(6, x, 16) for x in (11, 28))
        shared = left + right
        outfit = self.peak(17, 20, 72)
        words = [3*shared + .4*left, 2.4*shared + outfit + .4*right]
        masks, info = self.masks(words, [shared, outfit])
        self.assertTrue(info["shared_peak"])
        for y in (6, 17):
            self.assertGreater(masks[0, y, 11].item(), .9)
            self.assertGreater(masks[1, y, 28].item(), .9)
        reverse, _ = self.masks(words[::-1], [outfit, shared])
        torch.testing.assert_close(reverse, masks.flip(0), atol=1e-5, rtol=1e-5)

    def test_three_people_with_shared_jacket(self):
        a, b, c = (self.peak(5, x, 10) for x in (7, 20, 33))
        outfit = self.peak(18, 20, 46)
        masks, info = self.masks([a+.45*outfit, b, c], [outfit, b, c])
        self.assertTrue(info["lateral"])
        self.assertGreater(masks[1, 18, 20].item(), .95)
        rotated, _ = self.masks([b, c, a+.45*outfit], [b, c, outfit])
        torch.testing.assert_close(rotated, masks[[1, 2, 0]], atol=1e-5, rtol=1e-5)

    def test_stacked_subjects_are_not_forced_into_columns(self):
        peaks = [self.peak(y, x, 10) for y, x in [(6, 10), (22, 10), (12, 30)]]
        masks, info = self.masks(peaks, peaks)
        self.assertFalse(info["lateral"])
        self.assertGreater(masks[0, 6, 10].item(), .9)
        self.assertGreater(masks[1, 22, 10].item(), .9)


    def test_attention_offsets(self):
        from forge_autocast.engine import identity_bias
        for count in (2, 3, 4):
            m = torch.eye(count, count+1)
            self.assertTrue(torch.equal(identity_bias(m, 0, 0), torch.zeros(count+1)))
            for person in range(count):
                value = identity_bias(m, person, 1., True)
                expected = torch.full((count+1,), -7. if count == 3 else -4.)
                expected[person] = 1.15 if count == 3 else .65
                expected[-1] = 0.
                torch.testing.assert_close(value, expected)
                torch.testing.assert_close(identity_bias(m, person, .5, True), value*.5)
                self.assertEqual(identity_bias(m, person, -1., True)[person].item(), 0.)
