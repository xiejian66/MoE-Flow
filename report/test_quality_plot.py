"""A lost response cannot become a zero score or an apparent model gain."""
import math
import unittest

if __package__:
    from .quality_for_plots import comparable_quality, observed_quality
else:
    from quality_for_plots import comparable_quality, observed_quality


class QualityPlotTest(unittest.TestCase):
    def test_partial_likelihood_keeps_observed_f1(self):
        row = dict(questions="33", questions_with_generation="33", questions_with_nll="5",
                   f1="0", nll_nats_per_token="2.1")
        self.assertEqual(observed_quality(row, "f1"), 0)
        self.assertTrue(math.isnan(observed_quality(row, "nll_nats_per_token")))
        row["questions_with_generation"] = "0"
        self.assertTrue(math.isnan(observed_quality(row, "f1")))

    def test_incomplete_pairs_cannot_produce_deltas(self):
        row = dict(baseline="A0", questions="55", complete_pairs="0", delta_f1="56", delta_nll="")
        self.assertFalse(comparable_quality(row))
        row.update(complete_pairs="54", delta_nll="0")
        self.assertFalse(comparable_quality(row))
        row.update(complete_pairs="55", delta_f1="0")
        self.assertTrue(comparable_quality(row))
