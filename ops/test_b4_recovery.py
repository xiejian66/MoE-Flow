"""No remote calls. Reconnection is independent from service quality and speed."""
import unittest

from b4_recovery import check_plan, reason


class IndependentRecheck(unittest.TestCase):
    def test_identical_input(self):
        item=dict(sha256="same",offered_rps=10)
        c=dict(extra_high_control={"rate":7.5},simple_controls={"B4":{"layout":"B4"}},
               start_s=40,duration_s=620,timeout_s=120,challenge_manifests=[item]*3)
        plan=dict(label="B4",first_attempts=1,extra_attempts=1,diagnostic_rate=10,scheduled_high_rate=7.5)
        self.assertEqual(check_plan(c,plan),item)
        c["challenge_manifests"][1]=dict(item,sha256="different")
        with self.assertRaises(ValueError):
            check_plan(c,plan)

    def test_no_retest_for_bad_performance(self):
        r=dict(send_valid=True,matched_engine=True,drain_confirmed=False,accepted_levels=[],goodput=0)
        a=dict(MainPID="42",InvocationID="A",boot_id="boot",NRestarts="8",ActiveState="active")
        self.assertIsNone(reason(r,a,a))
        self.assertTrue(reason(r,a,dict(a,NRestarts="9")))
        self.assertTrue(reason(r,a,dict(a,InvocationID="B")))
        self.assertTrue(reason(r,a,{}))
        self.assertTrue(reason(dict(r,send_valid=False),a,a))
        self.assertTrue(reason(dict(r,matched_engine=False),a,a))


if __name__=="__main__":
    unittest.main()
