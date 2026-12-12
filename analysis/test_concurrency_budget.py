import random
import unittest

if __package__:
    from .concurrency_budget import bounds, live_time, RECENT
else:
    from concurrency_budget import bounds, live_time, RECENT


class ProgressAreaTest(unittest.TestCase):
    def test_single_token_termination_and_merged_intervals(self):
        self.assertEqual(live_time([40], 700_000), 0)
        self.assertEqual(live_time([10_000, 40_000, 70_000], 130_000), 90_000)
        self.assertEqual(live_time([0, 100, 100, 300_000], 300_000), RECENT)
        self.assertEqual(live_time([0, 100, 100, 300_000], 300_000, 200, 200_000), RECENT-100)

    def test_random_window_against_explicit_membership(self):
        rng = random.Random(1212)
        for _ in range(100):
            t = sorted(rng.randrange(600_000) for _ in range(rng.randrange(12)))
            end = rng.randrange(t[-1] if t else 0, 700_000)
            a = rng.randrange(700_000)
            b = a+500
            expected = sum(x < end and any(s <= x < s+RECENT for s in t[1:]) for x in range(a,b))
            self.assertEqual(live_time(t, end, a, b), expected)

    def test_hard_limit(self):
        self.assertEqual(bounds(64, 594)[0], 1356)
        self.assertLess(bounds(64, 1355)[1], .9)
        self.assertGreaterEqual(bounds(64, 1356)[1], .9)
        self.assertLess(bounds(128, 1650)[1], .9)
        self.assertEqual(live_time([i*RECENT for i in range(256)], 256*RECENT), 25_500_000)

    def test_reject_bad_input(self):
        for t, end in [([10, 5], 15), ([10,15], 14), ([10]*257, 11)]:
            with self.assertRaises(ValueError):
                live_time(t, end)
