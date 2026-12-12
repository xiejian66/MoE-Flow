import unittest
from realized_load import affine_envelope, rate_bounds


class ClockModel(unittest.TestCase):
    def test_drift_and_half_open_boundaries(self):
        probes=[dict(start_us=i,end_us=i,server_us=2*i+200) for i in (0,10,20)]
        result=affine_envelope(probes,5,15,[209,210,229,230])
        self.assertEqual((result["scale_lo"],result["scale_hi"]),(2.0,2.0))
        self.assertEqual(result["affine_arrivals_lo"],2)
        self.assertEqual(result["affine_arrivals_hi"],2)
        self.assertEqual(result["affine_rps_lo"],100000)

    def test_unavailable(self):
        probe=dict(start_us=0,end_us=1,server_us=4)
        self.assertFalse(affine_envelope([probe],0,12,[])["affine_feasible"])
        other=dict(start_us=8,end_us=9,server_us=2)
        self.assertFalse(affine_envelope([probe,other],0,12,[])["affine_feasible"])
        edge=dict(lower_us=0,upper_us=5,estimate_us=2)
        self.assertEqual(rate_bounds([1,3,4],edge,edge),(0,None))

    def test_all_compatible_clocks_are_inside_envelope(self):
        samples=[dict(start_us=t-2,end_us=t+1,server_us=101+3*t) for t in (0,10,20,30)]
        points=list(range(60,210,3))
        result=affine_envelope(samples,5,25,points)
        for slope in [2.6,2.9,3,3.1,3.4]:
            for offset in range(90,112):
                if all(r["start_us"]*slope+offset<=r["server_us"]<=r["end_us"]*slope+offset for r in samples):
                    count=sum(5*slope+offset<=x<25*slope+offset for x in points)
                    self.assertLessEqual(result["affine_arrivals_lo"],count)
                    self.assertGreaterEqual(result["affine_arrivals_hi"],count)
