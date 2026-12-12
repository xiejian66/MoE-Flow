import unittest

from budget_injection import matched


def cells():
    return [{key: dict(replica=r, max_gap_us=g, gaps=1)
             for key, r in zip(("a", "b", "c"), ("main", "aux", side))}
            for g, side in zip((99, 400, 110, 100), ("main", "aux", "main", "aux"))]


class BudgetInjection(unittest.TestCase):
    def test_matched_delta_and_routes(self):
        rows = list(matched(cells()))
        self.assertEqual([r["group"] for r in rows], ["main", "aux", "changed"])
        self.assertEqual(rows[0]["extra_interruption_delta_us"], -311)
        self.assertEqual(rows[0]["long_minus_short_us_64"], -10)

    def test_missing_stream_and_censored(self):
        data = cells()
        del data[1]["a"]
        data[2]["b"].update(max_gap_us=None, gaps=0)
        self.assertEqual([r["request_id"] for r in matched(data)], ["c"])

    def test_fail_closed(self):
        with self.assertRaises(ValueError):
            list(matched(cells()[:3]))
        data = cells()
        data[1]["b"]["replica"] = "unknown"
        with self.assertRaises(ValueError):
            list(matched(data))
        data = cells()
        data[0]["a"]["max_gap_us"] = None
        with self.assertRaises(ValueError):
            list(matched(data))


if __name__ == "__main__":
    unittest.main()
