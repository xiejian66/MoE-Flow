"""Lossless token-major EP6 packing, CPU tests against vLLM's rank-major order."""
import json, os, sys, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import ep_dispatch as ep
from design import engine, case

class TestEP(unittest.TestCase):
    def test_scope(self):
        def cmd(l,label):
            return engine(l,case(label,"screen"),list("01" if l=="pp2" else "012345"),Path("x"))
        self.assertEqual(cmd("pp2","E"),cmd("pp2","B"))
        self.assertNotIn("B1_EP_PACK",cmd("ep6","B")[1])
        self.assertEqual(cmd("ep6","E")[1]["B1_EP_PACK"],"1")
        self.assertNotIn("B1_P_COLLECTIVES",cmd("ep6","E+Pprobe")[1])
        self.assertEqual(cmd("ep6","U+Pprobe")[1]["B1_P_COLLECTIVES"],"1")
        self.assertEqual(cmd("ep6","E+Pprobe")[1]["B1_EP_PACK"],"1")

    def test_selection(self):
        for w,n,sizes in [(6,2,[6]*6),(6,2,[88]*6),(6,2,[134,6,7,0,6,6]),
                          (2,3,[134,6]),(6,4,[134,6,6,6,6,6]),(6,3,[6,7,5,8,5,7])]:
            self.assertFalse(ep.eligible(w,n,sizes))
        self.assertTrue(ep.eligible(6,3,[134,6,6,6,6,6]))

    def test_hook(self):
        patches={}
        with patch.dict(os.environ,MOE_LAYOUT="ep6",B1_EP_PACK="1"):
            ep.install(patches)
        self.assertEqual(len(patches[ep.MOD]),1)

    def test_abi_and_bit_patterns(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires CPU torch")
        torch.set_num_threads(1)
        g=torch.Generator().manual_seed(1337)
        def make(n,width,dt):
            data=torch.randint(0,256,(n,width*dt.itemsize),dtype=torch.uint8,generator=g)
            # Preserve every bit even in strided inputs and BF16 NaNs.
            return data.view(dt).T.contiguous().T
        for i in range(6):
            sz=[5,6,7,8,6,5]
            sz[i]+=128
            for parts in [[(128,torch.float32)],[(128,torch.bfloat16)],
                          [(8,torch.float32),(8,torch.int32)],[(8,torch.float32),(8,torch.int64)]]:
                fields=[(2048,torch.bfloat16),*parts]
                batches=[[make(n,w,dt) for w,dt in fields] for n in sz]
                payloads=[torch.cat([x.contiguous().view(torch.uint8) for x in batch],dim=1)
                          for batch in batches]
                ref=[torch.cat(items,dim=0) for items in zip(*batches)]
                for rank in range(6):
                    def all_gatherv(x,dim,sizes):
                        self.assertEqual((dim,sizes),(0,sz))
                        self.assertTrue(torch.equal(x,payloads[rank]))
                        return torch.cat(payloads)
                    comm=SimpleNamespace(rank_in_group=rank,world_size=6,all_gatherv=all_gatherv)
                    result=ep.transfer(comm,batches[rank],sz)
                    for a,b in zip(result,ref,strict=True):
                        self.assertEqual((a.shape,a.dtype),(b.shape,b.dtype))
                        self.assertTrue(a.is_contiguous() and torch.equal(a.view(torch.uint8),b.view(torch.uint8)))
                with tempfile.TemporaryDirectory() as root,patch.dict(os.environ,MOE_EVENT_DIR=root):
                    try:
                        for _ in range(48):
                            ep.dispatch(comm,batches[-1],sz)
                        records=list(Path(root).glob("ep-pack-*.jsonl"))
                        self.assertEqual(len(records),1)
                        doc=json.loads(records[0].read_bytes())
                        self.assertEqual(doc["calls"],48)
                        self.assertEqual(doc["sizes"],sz)
                        self.assertEqual(doc["rank"],5)
                    finally:
                        if ep._log is not None:
                            ep._log.close()
                        ep._log=ep._prev=None
                        ep._calls=0
                with self.assertRaises(RuntimeError):
                    ep.transfer(comm,[batches[-1][0].float(),*batches[-1][1:]],sz)
                comm.all_gatherv=lambda *a,**k: (_ for _ in ()).throw(RuntimeError("comm"))
                with self.assertRaisesRegex(RuntimeError,"comm"):
                    ep.transfer(comm,batches[-1],sz)



class TestAuditEP(unittest.TestCase):
    def test_alignment(self):
        with tempfile.TemporaryDirectory() as root:
            d=Path(root)
            for r in range(6):
                rows=[dict(seq=i+1,rank=r,calls=48,sizes=[6,6,134,7,6,5],
                       first_us=100*i+r,us=100*i+r+40,fields=[[2048,"bf16"],[128,"fp32"]],
                       row_bytes=4608) for i in range(4)]
                p=d/f"ep-pack-{r}.jsonl"
                p.write_text("".join(json.dumps(x)+"\n" for x in rows))
            result=ep.audit(d,10,340)
            self.assertEqual((result["matched"],result["boundary"],result["calls_per_rank"]),(2,2,96))
            rows[1]["sizes"][0]+=1
            p.write_text("".join(json.dumps(x)+"\n" for x in rows))
            with self.assertRaisesRegex(ValueError,"differs"):
                ep.audit(d,10,340)
            p.write_text(json.dumps(rows[0])+"\n")
            with self.assertRaisesRegex(ValueError,"uneven"):
                ep.audit(d,10,340)

if __name__=="__main__":
    unittest.main()
