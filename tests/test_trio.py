import unittest

import torch

from forge_autocast.routing import assign_peaks, exclusive_masks, trio_peaks, estimate_group


class TrioTests(unittest.TestCase):
    def test_best_total_instead_of_first_match(self):
        scores = torch.tensor([[9, 8, 1], [8, 1, 0], [0, 0, 7]])
        self.assertEqual(assign_peaks(scores, False), ([0, 1, 2], False))
        self.assertEqual(assign_peaks(scores, True), ([1, 0, 2], True))
        self.assertEqual(assign_peaks(scores[[2, 0, 1]], True), ([2, 1, 0], True))
        self.assertEqual(assign_peaks(torch.eye(4), False), (list(range(4)), False))

    def test_single_owner_and_no_tie_break_by_prompt_order(self):
        signal = torch.tensor([[1., 1., 0., -2.], [0., 1., 0., -3.], [0., 0., 1., -1.]])
        front = torch.tensor([.75, .9, 0., .25])
        expected = torch.tensor([[.75, 0., 0., 0.], [0., 0., 0., 0.], [0., 0., 0., .25]])
        for n in range(3):
            masks = exclusive_masks(signal.roll(n, 0), front)
            torch.testing.assert_close(masks, expected.roll(n, 0))
            self.assertTrue(((masks > 0).sum(0) <= 1).all())

    def test_ambiguous_third_peak(self):
        coords = torch.tensor([[.2, .5], [.6, .5], [.25, .75], [.3, .13]])
        initial = torch.arange(3)
        for third, chosen in [(1., [0, 2, 3]), (.62, [0, 1, 2])]:
            response = torch.tensor([2., 1.7, 1.4, third])
            for direction in (coords, 1-coords):
                # Rotation by 180 degrees preserves the separation of these peaks.
                self.assertEqual(trio_peaks(response, direction, initial).tolist(), chosen)

    def test_staggered_without_third_response(self):
        coords = torch.tensor([[.2, .5], [.6, .5], [.3, .8], [.7, .1]])
        initial = torch.arange(3)
        self.assertIs(trio_peaks(torch.tensor([2., 1.7, 1.4, 1.]), coords, initial), initial)

    def test_three_only(self):
        y, x = torch.meshgrid(torch.arange(32), torch.arange(48), indexing="ij")
        peaks = torch.stack([torch.exp(-((x-p)**2+(y-8)**2)/16) for p in (6, 18, 30, 42)]).flatten(1)
        for n in (3, 4):
            masks, _, info = estimate_group(peaks[:n], peaks[:n], (32, 48), 1)
            self.assertEqual(info["exclusive"], n == 3)
            self.assertEqual(bool(((masks > 0).sum(0) > 1).any()), n == 4)
            self.assertTrue(torch.isfinite(masks).all())
            self.assertTrue((masks.sum(0) <= 1.00001).all())


    def test_no_other_image_residual_at_owned_patch(self):
        from forge_autocast.routing import residual
        signal = torch.cat([torch.eye(3), torch.ones(3, 1)], dim=1)
        masks = exclusive_masks(signal, torch.tensor([1., .5, 1., 1.]))
        x = torch.ones(2, 1, 2, 2, 1)
        unit = torch.ones(1, 1)
        for scale in (0., .25, 3.):
            parts = [[i, unit, unit, v, False] for i, v in enumerate([1., scale, 4.])]
            result = residual(x, torch.zeros_like(x), parts, 1, masks, None)
            torch.testing.assert_close(result[0], torch.zeros_like(x[0]))
            torch.testing.assert_close(result[1].flatten(), torch.tensor([1., scale/2, 4., 0.]))


    def test_disputed_assignment_keeps_soft_attention(self):
        from forge_autocast.engine import identity_bias
        scores = torch.tensor([[9., 8., 1.], [8., 1., 0.], [0., 0., 7.]])
        _, sharpen = assign_peaks(scores, False)
        masks = torch.eye(3)
        torch.testing.assert_close(identity_bias(masks, 1, 1., sharpen), torch.tensor([-4., .65, -4.]))
        self.assertEqual(assign_peaks(torch.eye(3), False), ([0, 1, 2], True))
