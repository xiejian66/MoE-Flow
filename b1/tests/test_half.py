"""PP-only simulation of admission, release and cross-window checks."""
from pathlib import Path
from types import SimpleNamespace as Obj
import json, unittest, tempfile
import half_policy as h
from design import case,engine
from design import route_id

class Queue(list):
    def peek_request(self):
        return self[0]

def state(n=127):
    q=Obj(request_id='random-private',num_preemptions=0,resumable=False,
          status=Obj(name="WAITING"),num_computed_tokens=0,num_in_flight_tokens=0,
          num_output_placeholders=0,num_output_tokens=0,num_prompt_tokens=n,
          use_structured_output=False,max_tokens=256,sampling_params=Obj(ignore_eos=True))
    s=Obj(running=[Obj(is_prefill_chunk=False,num_output_placeholders=0,
        next_decode_eligible_step=8+(i%2)) for i in range(39)],waiting=Queue([q]),
        deferred_waiting=set(),num_waiting_for_streaming_input=0,max_num_active_reqs=64,
        _pause_state=Obj(name="UNPAUSED"),prefill_capacity_bound=False,
        scheduler_config=Obj(long_prefill_token_threshold=0),current_step=7,
        _half_tail=None,_half_block=False,get_kv_cache_usage=lambda:.25)
    s.get_request_counts=lambda:(len(s.running),len(s.waiting))
    return s

class TestSplit(unittest.TestCase):
    def test_eligible_and_bounds(self):
        q=state()
        self.assertEqual((h.pick(q,False)['due'],h.pick(q,False)['other']),(20,19))
        self.assertIsNone(h.pick(q,True))
        for code in (126,129,513):self.assertIsNone(h.pick(state(code),False))
        q.running=q.running[:23];self.assertIsNone(h.pick(q,False))
        q=state()
        q.running[0].is_prefill_chunk=True;self.assertIsNone(h.pick(q,False))
    def test_rejections(self):
        for k,v in dict(num_preemptions=1,resumable=True,num_in_flight_tokens=1,num_computed_tokens=1,
           num_output_placeholders=1,num_output_tokens=1,use_structured_output=True,
           max_tokens=255,sampling_params=Obj(ignore_eos=False),status=Obj(name="PREEMPTED")).items():
            s=state()
            setattr(s.waiting[0],k,v)
            self.assertIsNone(h.pick(s,False),k)
        for k,v in dict(deferred_waiting={1},num_waiting_for_streaming_input=1,
             get_request_counts=lambda:(40,2),get_kv_cache_usage=lambda:.85,
             _pause_state=Obj(name="PAUSED_ALL"),max_num_active_reqs=39,prefill_capacity_bound=True).items():
            s=state()
            setattr(s,k,v);self.assertIsNone(h.pick(s,False),k)
    def test_config_restored_on_failure(self):
        s=state()
        cfg=s.scheduler_config
        def panic(_):
            self.assertEqual(s.scheduler_config.long_prefill_token_threshold,64)
            self.assertIsNot(cfg,s.scheduler_config)
            self.assertEqual(cfg.long_prefill_token_threshold,0)
            raise RuntimeError("stop")
        with self.assertRaises(RuntimeError):h.enact(s,panic,False,None)
        self.assertIs(cfg,s.scheduler_config)
    def exercise(self,total,mode):
        s=state(total);q=s.waiting[0]
        cfg=s.scheduler_config
        seen=[]; events=[]
        def call(throttle):
            seen.append(s.scheduler_config.long_prefill_token_threshold)
            s.current_step+=1
            v=64 if len(seen)==1 else total-64
            if mode=='wrong' and len(seen)==1:v=total
            if mode=='lost' and len(seen)==2:v=0
            return Obj(preempted_req_ids=['x'] if mode=='preempt' else [],
                       num_scheduled_tokens={q.request_id:v,'old':1})
        def log(key,row):
            self.assertEqual(key,"pphalf");events.append(row)
        h.enact(s,call,False,log)
        self.assertIs(cfg,s.scheduler_config)
        h.enact(s,call,False,log)
        self.assertEqual(seen,[64,0]);self.assertIs(cfg,s.scheduler_config)
        return s,events
    def test_next_step(self):
        for n in (127,128):
            s,a=self.exercise(n,"ok")
            self.assertFalse(s._half_block)
            self.assertIsNone(s._half_tail)
            self.assertEqual([i['got'] for i in a],[64,n-64])
            with tempfile.TemporaryDirectory() as tmp:
                d=Path(tmp); f=d/'pphalf-7.jsonl'
                f.write_text(''.join(json.dumps(r)+'\n' for r in a))
                q=h.audit(d,0,a[-1]["us"]+1)
                self.assertTrue(q["complete"]);self.assertEqual(q["matched"],1)
                f.write_text(json.dumps(a[0])+'\n')
                self.assertFalse(h.audit(d,0,10**19)["complete"])
                a[1]['step']+=1
                f.write_text(''.join(json.dumps(r)+'\n' for r in a))
                with self.assertRaises(ValueError):h.audit(d,0,10**19)
    def test_bad_hit_disables(self):
        for mode in ("wrong","lost","preempt"):
            s,a=self.exercise(127,mode);self.assertTrue(s._half_block)
            self.assertFalse(a[-1]["ok"])
    def test_no_cross_application(self):
        cfg=case("T","screen")
        def cmd(k,label):return engine(k,case(label,"screen"),list('01' if k=="pp2" else '012345'),Path("x"))
        self.assertEqual(cmd("ep6","T"),cmd("ep6","B"))
        self.assertIn("pphalf.HalfPP2Scheduler",cmd("pp2","T")[0])
        self.assertNotIn("MOE_PP_STAGE_DIR",cmd("pp2","T")[1])
        self.assertIn("MOE_PP_STAGE_DIR",cmd("pp2","T+S+Ctrace")[1])
        for k in ("A","G","H","M","P","EPtrace"):
            with self.assertRaises(ValueError):case("T+"+k,"screen")
        self.assertNotEqual(route_id("x",cfg,"pp2"),route_id("x",case("B","screen"),"pp2"))
