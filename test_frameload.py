"""Synthetic runs whose true difference is known. Run: python -m unittest"""
import unittest

import numpy as np

import frameload as fl


def run(seed, lo, hi, n=600, shift=0.0, spikes=False):
    """frame_ms = 20 + 3 us per draw + noise, while the load wanders between lo and hi."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) * 5.0
    draws = (lo + hi) / 2 + (hi - lo) / 2 * np.sin(t / 180 + rng.uniform(0, 6))
    ms = 20 + 0.003 * draws + shift + rng.normal(0, 1, n)
    if spikes:
        ms[rng.choice(n, n // 50, replace=False)] += 400
    return np.column_stack([t, draws, ms])


class Known(unittest.TestCase):
    def test_different_load_same_speed(self):
        a, b = run(1, 2000, 8000), run(2, 4000, 12000)
        self.assertGreater(fl.fps(a) - fl.fps(b), 3)  # the average claims a big difference
        r = fl.compare(a, b, rounds=300)
        self.assertLess(abs(r["gap_ms"]), 0.7)  # at equal load there is none
        self.assertLess(r["covered"][1], 1)

    def test_known_shift_survives_spikes(self):
        r = fl.compare(run(3, 2000, 8000), run(4, 2000, 8000, shift=2, spikes=True), rounds=300)
        self.assertAlmostEqual(r["gap_ms"], 2, delta=0.5)
        self.assertTrue(r["ci"][0] < 2 < r["ci"][1])

    def test_no_shared_load(self):
        self.assertIsNone(fl.compare(run(5, 1000, 3000), run(6, 7000, 9000), rounds=10))

    def test_blocks_widen_the_interval_of_correlated_noise(self):
        def drifting(seed):
            a, rng = run(seed, 2000, 8000), np.random.default_rng(seed)
            e = np.zeros(len(a))
            for i in range(1, len(e)):
                e[i] = 0.9 * e[i - 1] + rng.normal(0, 2)
            a[:, 2] += e
            return a

        a, b = drifting(7), drifting(8)
        width = lambda block: np.subtract(*reversed(fl.compare(a, b, block=block, rounds=300)["ci"]))
        self.assertGreater(width(24), 1.3 * width(1))

    def test_no_interval_from_too_few_blocks(self):
        self.assertIsNone(fl.compare(run(1, 2000, 8000), run(2, 2000, 8000), block=300, rounds=10)["ci"])

    def test_blocks_do_not_cross_a_pause(self):
        a = run(1, 2000, 8000, n=200)
        a[100:, 0] += 25  # a short pause must count too
        t = fl.resample(a, 10, np.random.default_rng(0))[:, 0].reshape(-1, 10)
        self.assertEqual(np.ptp(t, axis=1).max(), 45)

    def test_fit(self):
        fixed, slope, r2 = fl.fit(run(9, 2000, 8000))
        self.assertAlmostEqual(fixed, 20, delta=0.5)
        self.assertAlmostEqual(slope * 1000, 3, delta=0.1)
        self.assertGreater(r2, 0.9)

    def test_extract(self):
        line = "\x1b[2m2026-01-01T10:00:0{}.5Z\x1b[0m INFO 25.0 fps, 40.0 ms/frame (x), 5000 draws/frame; y"
        rows = fl.extract([line.format(0), "something else", line.format(5)])
        self.assertEqual(rows.tolist(), [[0, 5000, 40], [5, 5000, 40]])
        self.assertEqual(len(fl.extract(["nothing"])), 0)


if __name__ == "__main__":
    unittest.main()
