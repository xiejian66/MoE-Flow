import unittest

from quality_review import observed


class CoverageTests(unittest.TestCase):
    def test_missing_traffic_does_not_become_an_answer(self):
        s=dict(questions=55,documents=37,questions_with_generation=0,
               questions_with_nll=0,questions_with_generation_and_nll=0,
               f1=0.0,nll_nats_per_token=None)
        self.assertIsNone(observed(s)["f1"])
        s.update(questions_with_generation=55)
        self.assertEqual(observed(s)["f1"],0.0)
        s.update(questions_with_nll=54,nll_nats_per_token=2.5,questions_with_generation_and_nll=54)
        self.assertIsNone(observed(s)["nll"])
        s.update(questions_with_nll=55,questions_with_generation_and_nll=55)
        self.assertEqual(observed(s)["nll"],2.5)
        s.update(questions_with_generation_and_nll=51)
        with self.assertRaises(ValueError):
            observed(s)
