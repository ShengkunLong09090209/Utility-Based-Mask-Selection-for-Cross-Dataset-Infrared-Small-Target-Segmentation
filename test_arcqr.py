import unittest

import numpy as np

from arcqr import Record, Selector, descriptor, fit, iou
from demo import example


class SelectorTests(unittest.TestCase):
    def test_empty_maps_and_hole(self):
        empty = np.zeros((5, 5))
        ring = np.ones_like(empty)
        ring[2, 2] = 0
        x = descriptor(empty, ring)
        self.assertEqual(x.shape, (43,))
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(tuple(x[23:25]), (1, 0))  # One component, one hole.
        self.assertEqual(iou(empty, empty), 1)
        self.assertEqual(iou(empty, ring), 0)

    def test_bad_maps(self):
        z = np.zeros((4, 4))
        for bad in [z[:2], z + np.nan, z + 1.1, z[:, :, None]]:
            with self.assertRaises(ValueError):
                descriptor(z, bad)

    def test_holdout_and_ties(self):
        z = np.zeros(43)
        eligible = [Record("A", "B", z, 0.5, 0.5), Record("B", "A", z, 0.5, 0.5)]
        excluded = [Record(s, t, z + 10, 0, 1)
                    for s, t in [("C", "A"), ("B", "C"), ("A", "A")]]
        model = fit(eligible + excluded, held_out="C")
        np.testing.assert_array_equal(model.model[0].mean_, z)
        self.assertEqual(model.threshold, -0.05)
        with self.assertRaises(ValueError):
            fit(eligible[:1] + excluded, held_out="C")
        b = np.full((3, 3), 0.5)
        mask, name, score = Selector(model.model, 0).select(b, b + 0.1)
        self.assertEqual((name, score), ("Base", 0.0))
        self.assertFalse(mask.any())

    def test_whole_mask_selection(self):
        rng = np.random.default_rng(42)
        rows = [Record.from_maps(s, t, *example(rng, i % 2))
                for s, t in [("A", "B"), ("B", "A")] for i in range(20)]
        selector = fit(rows, held_out="C")
        for clutter, expected in [(False, "Candidate"), (True, "Base")]:
            b, c, _ = example(rng, clutter)
            mask, name, _ = selector.select(b, c)
            self.assertEqual(name, expected)
            np.testing.assert_array_equal(mask, (b if clutter else c) > 0.5)


if __name__ == "__main__":
    unittest.main()
