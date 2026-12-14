"""Linux CPU tests with real Unix sockets, fake CUDA, original source anchors."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import pp_ready as j
from verify_ready import patched,load_handler

os.environ.update(MOE_LAYOUT="pp2",MOE_PP_MODE="native",B1_PP_TRANSPORT="off")
source=None


class Store(dict):
    def set(self,key,val):
        self[key]=val
    def check(self,names):
        return all(name in self for name in names)


class Event:
    handles={}
    def __init__(self,**kwargs):
        self.records=0
        self.complete=True
    def record(self,stream):
        self.records+=1
        self.complete=stream.complete
    def query(self):
        return self.complete
    def ipc_handle(self):
        assert self.records
        h=id(self).to_bytes(64,"big")
        self.handles[h]=self
        return h
    @classmethod
    def from_ipc_handle(cls,dev,h):
        return cls.handles[h]


class Stream:
    complete=True
    def __init__(self):
        self.waits=[]
    def wait_event(self,event):
        assert event.records>=2,"unrecorded source"
        self.waits.append((event,event.records))


class Array(list):
    def tobytes(self):
        return bytes(self)
    def tolist(self):
        return list(self)
    def any(self):
        return any(self)


def batch(step):
    return NS(req_ids=["X","Y"],num_reqs=2,num_tokens=2,num_tokens_after_padding=4,
              num_computed_tokens_np=Array([step,step]),num_scheduled_tokens=Array([1,1]),
              is_prefilling_np=Array([0,0]),has_prefill=False,num_draft_tokens=0,
              decode_graph_eligible=True,has_structured_output_reqs=False)


class Pair:
    def __init__(self,root):
        self.root=root
        self.store=Store()
        self.lanes=[]
        for rank in (0,1):
            h=NS(device=rank,broadcast_stream=Stream())
            cuda=NS(Event=Event,device=lambda d:nullcontext(),
                    current_stream=lambda d,h=h:h.broadcast_stream)
            self.lanes.append(j.Lane(rank,self.store,cuda,h,root,trace=True))
        self.x,self.y=self.lanes
    def close(self):
        for s in self.lanes:
            s.out.close()
            if s.sock:
                s.sock.close()
    def start(self,mode="FULL",change=None):
        for s in self.lanes:
            s.start()
            if mode=="empty":
                continue
            b=batch(s.step)
            if change:
                change(s.rank,b)
            s.prepare(b,mode)
    def side(self,s,mode="FULL"):
        if mode=="empty":
            return
        s.enter()
        if mode=="mask":
            s.finish("mask")
            return
        s.submit(s.handler,s.current)
        s.finish()
    def step(self,mode="FULL",late=False,change=None):
        self.start(mode,change)
        for s in (self.lanes if late else self.lanes[::-1]):
            self.side(s,mode)
    def warm(self):
        for _ in range(j.STARTUP):
            self.step()
        assert self.x.state==self.y.state=="active",(self.x.reason,self.y.reason)
        assert not self.x.handler.broadcast_stream.waits
    def read(self):
        return j.audit(self.root,0,10**17)


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory(dir=Path(__file__).parent)
        self.p=Pair(Path(self.tmp.name))
        self.x,self.y=self.p.lanes
    def tearDown(self):
        self.p.close()
        self.tmp.cleanup()
        Event.handles.clear()

    def test_mesh(self):
        self.p.warm()
        for _ in range(40):
            self.p.step()
        a=self.p.read()
        self.assertEqual((a["matched"],a["issue"],a["eligible"]),(40,0,40))
        self.assertEqual(self.x.gen,self.y.gen)
        self.assertEqual(set(self.x.gen),{5})
        self.assertTrue(all(e.records==6 for e in self.y.events))

    def test_no_peer(self):
        for i in range(15):
            self.x.start()
            b=batch(i)
            self.x.prepare(b,"FULL")
            self.p.side(self.x)
        self.assertEqual(self.x.reason,"handshake_timeout")
        self.assertFalse(self.x.handler.broadcast_stream.waits)

    def test_late(self):
        self.p.warm()
        for _ in range(4):
            self.p.step(late=True)
        self.p.step()
        a=self.p.read()
        self.assertEqual((a["matched"],a["timed_out"],a["issued"],a["issue"]),(1,4,5,0))
        self.assertEqual(self.x.count["stale"],4)

    def test_wrong_hash(self):
        self.p.warm()
        self.p.step(change=lambda r,b:b.req_ids.__setitem__(0,str(r)))
        self.assertEqual(self.x.state,"off")
        self.assertTrue(self.p.read()["issue"])
        self.assertFalse(self.x.handler.broadcast_stream.waits)

    def test_budget(self):
        self.p.warm()
        self.p.start()
        self.p.side(self.y)
        self.x.enter()
        self.x.enter_ns-=j.BUDGET_NS
        self.x.submit(self.x.handler,self.x.current)
        self.x.finish()
        self.assertEqual(self.x.kind,"timed_out")
        self.assertFalse(self.x.handler.broadcast_stream.waits)
        self.p.step()
        self.assertEqual(self.x.kind,"matched")

    def test_bad_generation(self):
        self.p.warm()
        self.p.start()
        self.y.send(j.WIRE.pack(b"R",self.y.session,self.y.step,0,2,self.y.tag))
        self.p.side(self.x)
        self.assertEqual(self.x.state,"off")
        self.assertFalse(self.x.handler.broadcast_stream.waits)

    def test_wrong_session(self):
        self.p.warm()
        self.p.start()
        self.y.send(j.WIRE.pack(b"R",j.ZERO,self.y.step,0,1,self.y.tag))
        self.p.side(self.x)
        self.assertEqual(self.x.state,"off")
        self.assertFalse(self.x.handler.broadcast_stream.waits)

    def test_bad_ack(self):
        self.p.warm()
        self.p.step()
        self.x.send(j.WIRE.pack(b"A",self.x.session,self.x.step,0,2,self.x.tag))
        self.y.service()
        self.assertEqual(self.y.state,"off")
        self.assertIn(0,self.y.busy)

    def test_masks_empty_nondecode(self):
        self.p.warm()
        for mode in ("mask","PIECEWISE","empty","NONE"):
            self.p.step(mode)
            self.p.step()
            self.p.step()
            self.assertEqual(self.x.kind,"streak")
            self.p.step()
            self.assertEqual(self.x.kind,"matched")
        self.assertEqual(self.p.read()["matched"],4)
        for key in ("has_prefill","num_draft_tokens","has_structured_output_reqs"):
            self.p.step(change=lambda r,b:setattr(b,key,True))
            self.assertEqual(self.x.kind,"non_decode")

    def test_backpressure(self):
        self.p.warm()
        self.x.handler.broadcast_stream.complete=False
        for _ in range(j.SLOTS+2):
            self.p.step()
        self.assertEqual(self.y.kind,"pool_full")
        self.assertEqual(len(self.x.pending),j.SLOTS)
        self.assertEqual(set(self.y.gen),{1})
        for e in self.x.done:
            e.complete=True
        self.x.handler.broadcast_stream.complete=True
        self.p.step()
        self.assertEqual(self.x.kind,"matched")
        self.assertEqual(self.y.gen[0],2)
        self.assertEqual(self.p.read()["issue"],0)

    def test_source_incomplete(self):
        self.p.warm()
        self.y.handler.broadcast_stream.complete=False
        for _ in range(j.SLOTS+1):
            self.p.step()
        self.assertEqual(self.y.kind,"pool_full")
        self.assertEqual(self.y.released,set(range(j.SLOTS)))
        self.assertEqual(set(self.y.gen),{1})

    def test_live_windows(self):
        self.p.warm()
        for _ in range(8):
            self.p.step()
        files=[[json.loads(l) for l in s.path.with_suffix(".jsonl").read_bytes().splitlines()]
               for s in self.p.lanes]
        i=10
        # Include the complete row, and clip the same row at an interior edge.
        left=min(f[i]["b"] for f in files)//1000
        right=max(f[i]["e"] for f in files)//1000+1
        self.assertEqual(j.audit(self.p.root,left,right)["matched"],1)
        self.assertEqual(j.audit(self.p.root,left+1,right)["partial"],1)
        self.assertEqual(j.audit(self.p.root,0,1)["matched"],0)
        self.p.start()
        self.p.side(self.y)
        with self.assertRaisesRegex(ValueError,"unmatched"):
            self.p.read()

    def test_source(self):
        r=patched(source)
        self.assertEqual(r[j.PP].count("ready.submit(self, input_batch)"),2)
        self.assertEqual(r[j.PP].count("ready.finish("),4)
        cls=load_handler(source,NS(),NS(),NS())
        self.assertTrue(hasattr(cls,"get_prev_sampled_outputs"))
        for txt in ("synchronize(","dist.barrier(","dist.broadcast(",".wait_stream("):
            self.assertNotIn(txt,Path(j.__file__).read_text())
        with patch.dict(os.environ,{"B1_PP_TRANSPORT":"fixed"}):
            with self.assertRaises(ValueError):
                patched(source)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",required=True,type=Path)
    source=parser.parse_args().source
    unittest.main(argv=[sys.argv[0]],verbosity=2)
