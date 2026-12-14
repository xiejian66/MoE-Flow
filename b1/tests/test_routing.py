from design import case
import copy
from unittest import TestCase
from routing import Guard, conflict, fit, key

NOW=10_000_000


def states(at=NOW):
    metrics=dict(num_requests_waiting=0,kv_cache_usage_perc=.1,num_preemptions_total=0)
    return [dict(name=name, pending_prompt=n*128,pending_requests=n,active=a,oldest_pending_ms=n*132,
                 sample_us=at-100,metrics=metrics.copy()) for name,n,a in [("main",1,36),("aux",0,40)]]


def table(main_time=9000000,gap=100000):
    samples=[dict(group=group,at=at,first=160000,elapsed=elapsed,decode=elapsed-160000,gap=g,
                  pair=states()) for group,elapsed,g in (("main",main_time,gap),("aux",12000000,100000))
             for at in (30,80) for i in range(12)]
    return fit(samples,"test")


def warmed(mode="active",cost=None):
    g=Guard(mode,cost if cost is not None else table())
    g.healthy_since=NOW-2_000_000
    return g


class Router(TestCase):
    def test_active_and_budget(self):
        g=warmed()
        self.assertEqual(g.decide(states(),"aux","a",127,True,NOW)[0],"main")
        g.observe("first_content",NOW+100000,{"request_id":"a"})
        self.assertEqual(g.decide(states(),"aux","b",128,True,NOW+120000)[1]["reason"],"budget")
        self.assertEqual(g.decide(states(),"aux","c",128,True,NOW+1100000)[0],"main")

    def test_temporal_development_support(self):
        samples=[dict(group=g, at=t, first=150000, elapsed=elapsed, decode=elapsed-150000,
                      gap=100000, pair=states())
                 for g,elapsed in (("main",9000000),("aux",12000000))
                 for t in (179,180) for i in range(20)]
        self.assertEqual(fit(samples[:-1],"x",extended=True)["usable"],0)
        samples[0]["gap"]=500000
        self.assertTrue(fit(samples,"x",extended=True)["usable"])
        samples[1]["gap"]=110001
        self.assertEqual(fit(samples,"x",extended=True)["usable"],0)
        self.assertEqual(case("Rprobe","screen")["window"],"rdev")
        self.assertEqual(case("Pprobe","screen")["window"],"dev")
        self.assertEqual(case("R","screen")["window"],"screen")

    def test_shadow(self):
        g=warmed("shadow")
        actual,r=g.decide(states(),"aux","a",127,True,NOW)
        self.assertEqual((actual,r["proposed"]),("aux","main"))
        self.assertFalse(g.sent)

    def test_probe(self):
        def seq():
            g=warmed("probe")
            return [g.decide(states(NOW+i*1100000),"aux",str(i),128,True,NOW+i*1100000)[0]
                    for i in range(40) if not g.observe("first_content",NOW+(i-1)*1100000+10000,{"request_id":str(i-1)})]
        self.assertEqual(seq(),seq())
        self.assertEqual(set(seq()),{"main","aux"})

    def test_no_improvement(self):
        for cost in (table(13000000),table(gap=115000),fit([],None)):
            self.assertEqual(cost["usable"],0)
            self.assertEqual(warmed(cost=cost).decide(states(),"aux","a",128,True,NOW)[0],"aux")

    def test_stale_kv_preemption(self):
        for name,v in (("kv_cache_usage_perc",.91),("num_requests_waiting",1),("num_preemptions_total",1)):
            pair=states()
            pair[0]["metrics"][name]=v
            self.assertEqual(warmed().decide(pair,"aux","x",128,True,NOW)[0],"aux")
        self.assertEqual(warmed().decide(states(1),"aux","a",128,True,NOW)[1]["reason"],"stale")

    def test_conflict_only(self):
        for field,value in (("pending_requests",2),("active",40),("oldest_pending_ms",800),("active",4)):
            s=states()
            s[0][field]=value
            self.assertEqual(warmed().decide(s,"aux","x",127,True,NOW)[0],"aux")
        self.assertEqual(warmed().decide(states(),"main","x",128,True,NOW)[0],"main")
        self.assertEqual(warmed().decide(states(),"aux","x",129,True,NOW)[0],"aux")
        self.assertEqual(warmed().decide(states(),"aux","x",128,False,NOW)[0],"aux")

    def test_stream_error_or_slow(self):
        for event in ("transport_error","end","first_content"):
            g=warmed()
            g.decide(states(),"aux","x",127,True,NOW)
            g.observe(event,NOW+310000,dict(request_id="x"))
            g.observe("end",NOW+350000,dict(request_id="x",upstream_status=200))
            self.assertFalse(g.sent)
            self.assertEqual(g.decide(states(),"aux","b",128,True,NOW+1200000)[1]["reason"],"recover")

    def test_frozen_id(self):
        g=Guard("fixed",mapping={"one":"main"})
        self.assertEqual(g.decide(states(),"aux","one",128,True,NOW)[0],"main")
        with self.assertRaises(ValueError):
            g.decide(states(),"aux","other",128,True,NOW)
