import unittest

from engine_pairs import cohort, paired


class ServerPairTests(unittest.TestCase):
    def raw(self):
        return ({"req":dict(status="timeout",input_tokens=128,server_itl_p95_us=50)},
                {"req":dict(server_us=2_000_000,replica="a",input_tokens=128),
                 "old":dict(server_us=999_999),"just":dict(server_us=1_000_000),
                 "tie":dict(server_us=2_000_000)},
                {"req":dict(finish_reason="length",prompt_tokens=128,
                            token_times_us=[2_010_000+i*50 for i in range(256)])})

    def test_timed_out_stream_with_complete_engine(self):
        args=self.raw()
        a=cohort(*args)
        args[0]["req"]["status"]="success"
        b=cohort(*args)
        summary,details=paired(("x",{"req"},a),("x",{"req"},b))
        self.assertEqual((summary["engine_both"],summary["wsl_both"]),(1,0))
        self.assertEqual((summary["gap_us_A_p95"],details[0]["prior_second_A"]),(50,1))
        self.assertEqual(summary["last_us_B_p95"],22_750)

    def test_empty_intersection_not_zero_latency(self):
        a=cohort(*self.raw())
        summary,details=paired(("x",{"req"},a),("x",{"req"},{}))
        self.assertEqual(details,[])
        self.assertIsNone(summary["gap_us_A_p95"])
        with self.assertRaises(ValueError):
            paired(("x",{"req"},a),("y",{"req"},a))

    def test_invalid_success_or_clock(self):
        args=self.raw()
        args[0]["req"]["status"]="success"
        with self.assertRaises(ValueError):
            cohort(*args[:2],{})
        args[2]["req"]["token_times_us"][1]=3
        with self.assertRaises(ValueError):
            cohort(*args)
