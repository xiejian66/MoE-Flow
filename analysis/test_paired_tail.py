import unittest
from fractions import Fraction

from paired_tail import density, pair, quantile, summary
from realized_load import clock_edges, clock_slopes


class ClockBounds(unittest.TestCase):
    def test_single_fractional_slope_rounds_outward(self):
        samples = [dict(start_us=t, end_us=t, server_us=s)
                   for t, s in ((0, 99), (3, 101), (6, 103))]
        slopes = clock_slopes(samples)
        self.assertEqual(slopes, (Fraction(2, 3), Fraction(2, 3)))
        self.assertEqual(clock_edges(samples, slopes, 1), (99, 100))
        self.assertEqual(clock_edges(samples, slopes, -1), (98, 99))
        self.assertEqual(clock_edges(samples, slopes, 3), (101, 101))

    def test_overlapping_probes_and_uncertain_boundaries(self):
        samples = [dict(start_us=t - 1, end_us=t + 2, server_us=10 + t)
                   for t in (0, 1, 20)]
        slopes = clock_slopes(samples)
        self.assertEqual(slopes, (Fraction(20, 23), Fraction(20, 17)))
        for t in (-10, 1, 12, 20, 400):
            lo, hi = clock_edges(samples, slopes, t)
            self.assertLessEqual(lo, 10 + t)
            self.assertGreaterEqual(hi, 10 + t)

    def test_unusable_probes(self):
        with self.assertRaises(ValueError):
            clock_slopes([dict(start_us=5, end_us=4, server_us=100)])
        self.assertIsNone(clock_slopes([]))
        self.assertIsNone(clock_slopes([dict(start_us=5, end_us=5, server_us=s) for s in (5, 6)]))


class PairedTail(unittest.TestCase):
    def test_sliding_half_open_window(self):
        self.assertEqual(density([1_000_000, 0, 0, 999_999]), 3)
        self.assertEqual(density([4, 2, 5, 4, 7], 2), 3)
        for stamps, width in (([], 1), ([0], 0), ([1], -1)):
            with self.assertRaises(ValueError):
                density(stamps, width)

    def test_nearest_rank_and_ties(self):
        self.assertEqual(quantile(range(1, 1551)), 1473)
        self.assertEqual(quantile([8, 2, 1], 1), 8)
        with self.assertRaises(ValueError):
            quantile([])
        a = {str(i): dict(offset_us=i, prompt=128, total_us=i) for i in range(20)}
        a["19"]["total_us"] = 18
        pairs = pair(a, a)
        self.assertEqual([r["request_id"] for r in pairs if r["in_B_tail"]], ["18", "19"])

    def test_reject_different_sets_times_and_lengths(self):
        base = dict(offset_us=0, prompt=128, total_us=200)
        for other in ({"b": base}, {"a": dict(base, prompt=129)}, {"a": dict(base, offset_us=1)}):
            with self.assertRaises(ValueError):
                pair({"a": base}, other)
        with self.assertRaises(ValueError):
            pair({}, {})

    def test_grouped_statistics_keep_same_ids(self):
        def row(i, total, passed):
            return dict(offset_us=i*400_000, prompt=128, total_us=total, group="main",
                        server_us=1, other_us=total-1, first_us=1, visible_gap_us=1,
                        engine_gap_us=1, pass_slo=passed, pre_lo_us=0, pre_hi_us=1,
                        post_lo_us=0, post_hi_us=1)
        a = {str(i): row(i, 10+i, i != 1) for i in (3, 2, 1)}
        b = {str(i): row(i, 30 if i == 2 else 5, i != 2) for i in (1, 2, 3)}
        data = summary(pair(a, b))
        self.assertEqual(data["all"]["total"]["faster"], 2)
        self.assertEqual(data["all"]["gained"], 1)
        self.assertEqual(data["all"]["lost"], 1)
        self.assertEqual(data["B_tail"]["total"]["A2"]["mean"], 12)
        self.assertEqual(data["B_tail"]["begin_s"], .8)
        self.assertEqual(data["others"]["count"], 2)
