"""Checks for matched latency deltas independent of the service target."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if __package__:
    from . import optimization_effects as app
else:
    import optimization_effects as app


def stream(value,done=True):
    return dict(done=done,prompt=32,tokens=16,**{metric:value for metric in app.TIMES})


def fixture():
    score=dict(manifest_sha256="workload",window_start_s=40,window_duration_s=620,lag_limit_ms=20,
               success=4,passes=0,output_tokens_s=500,goodput_rps=0)
    x=dict(a=stream(80),b=stream(100),c=stream(900),d=stream(2000))
    y=dict(d=stream(None,False),c=stream(1100),b=stream(120),a=stream(40))
    y["c"]["tokens"]=15
    y["b"]["visible_gap"]=None
    return {"a":(score,x,"a.json"),
            "b":(dict(score,success=3,passes=1,goodput_rps=1/620,output_tokens_s=450),y,"b.json")}


def paired(w):
    with patch.object(app,"window",side_effect=w.__getitem__):
        return app.compare("before-after","a","b","primary","steady-decode","2.5","1")


class Matched(unittest.TestCase):
    def test_reordered_partial_and_unequal_lengths(self):
        r=paired(fixture())
        self.assertEqual((r["planned"],r["child_success"],r["common_completed"],r["same_lengths"]),(4,3,3,2))
        self.assertEqual((r["visible_total_faster"],r["visible_total_slower"]),(1,1))
        self.assertEqual(r["visible_total_median_paired_delta_us"],-10)
        self.assertAlmostEqual(r["visible_total_pct"],20)
        self.assertEqual((r["visible_gap_n"],r["visible_gap_pct"]),(1,-50))
        self.assertAlmostEqual(r["output_pct"],-10)
        self.assertIsNone(r["goodput_pct"])

    def test_equal_delays_and_missing_observations(self):
        w=fixture()
        w["b"][1]["a"]["visible_gap"]=None
        w["b"][1]["b"]["engine_first"]=100
        r=paired(w)
        self.assertEqual(r["visible_gap_n"],0)
        self.assertIsNone(r["visible_gap_pct"])
        self.assertEqual(r["engine_first_pct"],0)
        self.assertEqual(r["engine_first_slower"],0)
        self.assertEqual(app.p95(range(1,21)),19)

    def test_target_change_cannot_change_latency(self):
        w=fixture()
        r=paired(w)
        w["a"][0].update(passes=4,goodput_rps=4/620)
        q=paired(w)
        self.assertNotEqual(r["parent_passes"],q["parent_passes"])
        for m in (*app.TIMES,"output"):
            self.assertEqual(r[m+"_pct"],q[m+"_pct"])

    def test_reject_misaligned_runs(self):
        for key in ("manifest_sha256","window_start_s","window_duration_s","lag_limit_ms"):
            w=fixture()
            w["a"][0][key]="other"
            with self.assertRaises(ValueError):
                paired(w)
        w=fixture()
        w["b"][1]["new"]=w["b"][1].pop("a")
        with self.assertRaises(ValueError):
            paired(w)

    def test_each_round_has_one_vote(self):
        r=paired(fixture())
        rows=[r,dict(r,round="2",output_pct=20,visible_gap_pct=None),
              dict(r,round="3",output_pct=30,visible_gap_pct=10),
              dict(r,scope="development",output_pct=1000)]
        result={item["metric"]:item for item in app.aggregate(rows)}
        self.assertEqual(result["output"]["median_pct"],20)
        self.assertEqual(result["output"]["favored_child"],2)
        self.assertEqual(result["visible_gap"]["favored_child"],1)
        self.assertEqual(result["visible_gap"]["median_pct"],-20)
        self.assertEqual(result["visible_gap"]["available"],2)
        self.assertEqual(result["visible_gap"]["rounds"],3)

    def test_independent_clock_origins_and_duplicate_evidence(self):
        with TemporaryDirectory() as tmp, patch.object(app,"ROOT",Path(tmp)), patch.object(app,"RUNS",Path(tmp)):
            self.addCleanup(app.window.cache_clear)
            d=Path(tmp)/"sample"/"assembled"
            d.mkdir(parents=True)
            def write(file,record):
                file.write_text(json.dumps(record)+"\n")
            write(d/"score.json",dict(client_run_id="sample",send_valid=True,matched_engine=True,planned=1,success=1))
            row=dict(request_id="i",status="success",tokens=2,input_tokens=30,server_itl_p95_us=10,
                     client_chunk_p95_us=12,server_tpot_us=10,ttft_us=74)
            write(d/"per-request.jsonl",row)
            write(d/"routes.jsonl",dict(request_id="i",server_us=30))
            write(d/"tokens.jsonl",dict(request_id="i",token_times_us=[90,100]))
            write(d.parent/"client.jsonl",dict(request_id="i",status="success",send_us=5000000,end_us=5000100))
            _,x,_=app.window("sample")
            self.assertEqual((x["i"]["engine_first"],x["i"]["visible_first"],x["i"]["visible_total"]),(60,74,100))
            for file in (d/"per-request.jsonl",d/"routes.jsonl",d/"tokens.jsonl",d.parent/"client.jsonl"):
                app.window.cache_clear()
                raw=file.read_bytes()
                file.write_bytes(raw*2)
                with self.assertRaises(ValueError):
                    app.window("sample")
                file.write_bytes(raw)


if __name__=="__main__":
    unittest.main()
