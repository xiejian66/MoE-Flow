"""Boundary checks for the explanation of formal concurrency."""
import unittest

if __package__:
    from .acceptance import LEVELS, explain
else:
    from acceptance import LEVELS, explain


class Acceptance(unittest.TestCase):
    def setUp(self):
        self.req=[dict(request_id=str(i), status="success", input_tokens=2048, ttft_us=2000000,
                       client_chunk_p95_us=100000, single=False, passes=True) for i in range(20)]
        self.req[0].update(input_tokens=2049,ttft_us=8000000)
        self.req[1].update(single=True,client_chunk_p95_us=None)
        self.req[-1].update(status="failure",passes=False)
        c={str(k):0.9 if k <= 64 else 0 for k in LEVELS}
        self.score=dict(planned=20, success=19, passes=19, pass_ratio=0.95, send_valid=True,
                        matched_engine=True, workload="formal", window_duration_s=620,
                        server_window_duration_bounds_s=[600,640], queue={"stable":True},
                        queue_edge_bounds={"certified_stable":True}, drain_confirmed=True,
                        queue_clock_corners=[dict(queue={"stable":True}) for _ in range(4)],
                        progress=dict(fraction_at_or_above=c),guaranteed_coverage_lower_bound=c.copy(),
                        accepted_levels=[8,16,32,64],goodput_rps=19/620)

    def test_equal_limits(self):
        detail=explain(self.score,self.req)
        self.assertEqual((detail["accepted"],detail["shortfall"]),("8,16,32,64",0))
        self.assertEqual(detail["failed_128"],"progress")

    def test_lower_bound_excludes_64(self):
        self.score["guaranteed_coverage_lower_bound"]["64"]=0.8999999
        self.score["accepted_levels"].pop()
        detail=explain(self.score,self.req)
        self.assertEqual(detail["failed_64"],"progress")
        self.assertEqual(detail["accepted"],"8,16,32")

    def test_unobservable_gap(self):
        self.req[2].update(client_chunk_p95_us=None,passes=False)
        self.score.update(passes=18, pass_ratio=0.9,accepted_levels=[])
        detail=explain(self.score,self.req)
        self.assertEqual((detail["failed_64"],detail["interval_only"],detail["shortfall"]),("delay",1,1))

    def test_clock_corner_fails(self):
        self.score["queue_clock_corners"][-1]["queue"]["stable"]=False
        self.score["accepted_levels"]=[]
        self.assertEqual(explain(self.score,self.req)["failed_64"],"queue")

    def test_never_grant_undrained(self):
        self.score["drain_confirmed"]=False
        with self.assertRaisesRegex(ValueError,"accepted levels"):
            explain(self.score,self.req)

    def test_duplicate_id(self):
        self.req[2]["request_id"]=self.req[1]["request_id"]
        with self.assertRaisesRegex(ValueError,"unique ID"):
            explain(self.score,self.req)

    def test_short_duration(self):
        self.score["server_window_duration_bounds_s"][0]=599.999
        self.score["accepted_levels"]=[]
        self.assertEqual(explain(self.score,self.req)["failed_64"],"duration")


if __name__ == "__main__":
    unittest.main()
