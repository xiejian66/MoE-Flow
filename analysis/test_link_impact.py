"""Exercise connection grouping without any model or network services."""
import json
from pathlib import Path
import tempfile
import unittest

from link_impact import summarize


def save(path,*rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf8")


class Connections(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name).resolve()
        self.engine=self.root/"runs/run/assembled"
        self.client=self.root/"runs/run/measure/replay"
        self.meta=dict(run_id="run",planned="3",success="1",passes="1",source="runs/run/assembled/score.json")
        save(self.engine/"assemble-command.json",["eval/assemble.py","runs/plan","/mnt/c/old/runs/run/measure/replay"])
        save(self.engine/"score.json",dict(planned=3,passes=1,success=1,client_run_id="run",manifest_sha256="x",window_start_s=1))
        save(self.client/"client-meta.json",dict(origin_us=0,manifest_sha256="x"))
        self.clients=[dict(request_id=str(i),scheduled_us=i*1_000_000,dispatch_us=i*1_000_000+1,
                      send_us=i*1_000_000+3,connection=state,status="success" if i<2 else "failure",
                      http_status=200 if i<2 else 502) for i,state in enumerate(("new","new","reused"))]
        save(self.client/"client.jsonl",*self.clients)
        save(self.engine/"per-request.jsonl",*(dict(request_id=str(i),planned_us=i*1_000_000,
            status=status,input_tokens=2047+i,ttft_us=400 if i==1 else None,client_chunk_p95_us=None,
            passes=i==1) for i,status in enumerate(("warmup","success","failure","missing")) if i))
        save(self.engine/"routes.jsonl",dict(request_id="1",server_us=125,replica="main"))
        save(self.engine/"tokens.jsonl",dict(request_id="1",token_times_us=[315]))

    def test_counts_warmup_and_own_clock(self):
        result={r["connection"]:r for r in summarize(self.root,self.meta)}
        self.assertEqual(sum(r["planned"] for r in result.values()),3)
        self.assertEqual(result["new"]["input_bucket"],"1-2048")
        self.assertEqual(result["new"]["p95_route_to_first_token_us"],190)
        self.assertEqual(result["new"]["p95_dispatch_to_headers_us"],2)
        self.assertEqual(result["new"]["n_visible_request_p95_us"],0)
        self.assertEqual(result["reused"]["input_bucket"],"2049+")
        self.assertEqual(result["reused"]["http_errors"],1)
        self.assertEqual(result["unmarked"]["missing"],1)

    def test_timestamp_rejects_wrong_replay(self):
        self.clients[-1]["scheduled_us"]+=1
        save(self.client/"client.jsonl",*self.clients)
        with self.assertRaisesRegex(ValueError,"WSL identity mismatch"):
            summarize(self.root,self.meta)

    def test_duplicate_ids_and_score_drift(self):
        with self.assertRaisesRegex(ValueError,"do not reconcile"):
            summarize(self.root,{**self.meta,"passes":"2"})
        save(self.client/"client.jsonl",*self.clients,self.clients[-1])
        with self.assertRaisesRegex(ValueError,"WSL identity mismatch"):
            summarize(self.root,self.meta)


if __name__=="__main__":
    unittest.main()
