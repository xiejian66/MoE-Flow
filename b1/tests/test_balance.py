from unittest import TestCase
from types import SimpleNamespace as S
from pp_policy import defer_one, split_load
from design import case, engine
from pathlib import Path


def req(target=101,**kw):
    data=dict(request_id="s",num_computed_tokens=160,num_prompt_tokens=127,max_tokens=256,
              num_output_placeholders=1,next_decode_eligible_step=target,is_prefill_chunk=False)
    return S(**{**data, **kw})


class Pending(list):
    def peek_request(self):
        return self[0]


class Balance(TestCase):
    def setUp(self):
        self.s=S(current_step=100, running=[req(),req(),req(),req(102)],
                 waiting=Pending([req(0,num_computed_tokens=0,request_id="a")]),
                 prefill_capacity_bound=False,get_request_counts=lambda:(4,1),
                 get_kv_cache_usage=lambda:.08)

    def test_decision(self):
        self.assertEqual(defer_one(self.s,False,None),("a",3,1))
        self.assertIsNone(defer_one(self.s,False,"a"))
        self.assertIsNone(defer_one(self.s,True,None))
        self.s.current_step+=1
        # Mirror native AsyncScheduler's two-step decode eligibility update.
        for r in self.s.running[:3]:
            r.next_decode_eligible_step=self.s.current_step+2
        self.assertIsNone(defer_one(self.s,False,None))

    def test_inflight(self):
        end=req(102,num_computed_tokens=382)
        self.s.running.append(end)
        self.assertEqual(split_load(self.s.running,101),(3,1))
        end.num_computed_tokens=381
        self.assertIsNone(defer_one(self.s,False,None))
        end.next_decode_eligible_step=104
        self.assertIsNone(split_load(self.s.running,101))

    def test_fallback(self):
        for name,value in (("prefill_capacity_bound",True),("get_kv_cache_usage",lambda:.95),
                           ("get_request_counts",lambda:(4,2))):
            old=getattr(self.s,name)
            setattr(self.s,name,value)
            self.assertIsNone(defer_one(self.s,False,None))
            setattr(self.s,name,old)
        self.s.waiting[0].num_prompt_tokens=512
        self.assertIsNone(defer_one(self.s,False,None))
        self.s.waiting.append(req())
        self.assertIsNone(defer_one(self.s,False,None))

    def test_ep6_limit(self):
        with self.assertRaises(ValueError):
            case("H+Pprobe","screen")
        def config(label,lay):
            return engine(lay,case(label,"screen"),list("21" if lay=="pp2" else "034567"),Path("z"))
        self.assertEqual(config("U+Pprobe","pp2"),config("F","pp2"))
        self.assertEqual(config("U+Pprobe","ep6")[1]["B1_P_PADDING"],"1")
        self.assertNotIn("B1_P_PADDING",config("U","ep6")[1])
        self.assertNotIn("--scheduler-cls",config("U","ep6")[0])
        self.assertNotIn("--compilation-config",config("Pprobe","ep6")[0])
        self.assertIn('{"max_prefill_cudagraph_capture_tokens":32}',config("U","ep6")[0])

    def test_mixed_graph_only(self):
        import json
        def config(label,lay):
            return engine(lay,case(label,"screen"),list("21" if lay=="pp2" else "034567"),Path("z"))
        self.assertEqual(config("M","ep6"),config("F","ep6"))
        args=config("M","pp2")[0]
        comp=json.loads(args[args.index("--compilation-config")+1])
        self.assertEqual(set(comp),{"prefill_cudagraph_capture_token_sizes"})
        self.assertEqual(comp["prefill_cudagraph_capture_token_sizes"][-3:],[128,152,160])
        args=config("M+H","pp2")[0]
        self.assertEqual(args.count("--compilation-config"),1)
        self.assertEqual(len(json.loads(args[args.index("--compilation-config")+1])),2)

    def test_group_isolation(self):
        with self.assertRaises(ValueError):
            case("G+H","screen")
        def config(label,lay):
            return engine(lay,case(label,"screen"),list("21" if lay=="pp2" else "034567"),Path("z"))
        self.assertEqual(config("A+H","ep6"),config("F","ep6"))
        args=config("A+H","pp2")[0]
        self.assertIn("ppbalance.BalancedPP2Scheduler",args)
        self.assertIn("16,22,24,26,32",args[args.index("--compilation-config")+1])
        self.assertNotIn("--scheduler-cls",config("H","pp2")[0])
        self.assertNotIn("--compilation-config",config("A","pp2")[0])
