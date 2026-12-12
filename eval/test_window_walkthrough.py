"""Small deterministic examples for the independent window reconstruction. No model calls or run data."""
from collections import Counter
from pathlib import Path
import random
import unittest
from unittest.mock import patch

if __package__:
    from . import window_walkthrough as w
else:
    import window_walkthrough as w


class Windows(unittest.TestCase):
    def test_planned_arrival_boundary(self):
        self.assertEqual([w.cohort(t,100,120) for t in (99,100,119,120)],
                         ["before","measured","measured","after"])

    def test_probe_boundaries_skip_straddling_probe(self):
        probes=[dict(start_us=a,end_us=b,server_us=t) for a,b,t in
                [(1,3,500),(4,6,600),(5,9,650),(8,10,800),(11,14,900)]]
        edge,proof=w.estimate_edge(probes,7)
        self.assertEqual(edge,dict(lower_us=600,estimate_us=700,upper_us=800))
        self.assertEqual(proof["before"],probes[1])
        with self.assertRaisesRegex(ValueError,"bracket"):
            w.estimate_edge(probes,0)

    def test_first_commit_never_counts_and_equal_time_is_one_stream(self):
        self.assertEqual(list(w.intervals([1],500)),[])
        self.assertEqual(list(w.intervals([1,10,10,15,19],19)),[(10,15),(15,19)])
        self.assertEqual(list(w.intervals([1,3,200004],200006)),[(3,100003),(200004,200006)])
        for seq,end in [([1,3],2),([5,3],8),([1.0,5],8)]:
            with self.assertRaises(ValueError):
                list(w.intervals(seq,end))

    def test_pointwise_oracle_including_many_overlapping_streams(self):
        # Compare against the definition at every integer microsecond in a small window.
        rng=random.Random(78)
        records=[]
        changes=Counter()
        for _ in range(30):
            ts=sorted(rng.choices([0,1,5,99995,100000,100007,100025,100072],k=rng.randint(1,6)))
            end=max(ts)+rng.randrange(30)
            records.append((ts,end))
            for a,b in w.intervals(ts,end):
                changes[a]+=1
                changes[b]-=1
        bounds={"estimate":(99980,100080),"inner":(99998,100022)}
        h=w.integrate(changes,bounds)
        for name,(a,b) in bounds.items():
            counts=Counter(sum(t<end and any(t-100000<x<=t for x in ts[1:]) for ts,end in records)
                           for t in range(a,b))
            self.assertEqual(h[name],counts)

    def test_warmup_and_commit_boundaries(self):
        windows={"estimate":(10,20),"inner":(12,18),"outer":(9,21)}
        plan={"pre":{"cohort":"before"},"current":{"cohort":"measured"}}
        raw=[dict(request_id="pre",token_ids=[1,2,3],token_times_us=[1,9,10],server_end_us=16),
             dict(request_id="current",token_ids=[1,2,3,4],token_times_us=[12,14,19,20],server_end_us=22)]
        with patch.object(w,"rows",return_value=raw):
            engine,output,hist,sample=w.engine_events(Path("."),plan,windows)
        self.assertEqual(output["estimate"],{"before":1,"measured":3})
        self.assertEqual(engine["current"]["after"],1)
        self.assertEqual(len(sample["streams"]),2)
        self.assertEqual(hist["estimate"],{1:8,2:2})
        self.assertEqual(hist["inner"],{1:4,2:2})
        stats,calc=w.window_stats(hist,windows,output)
        self.assertEqual(stats["output_tokens_s"],400000)
        self.assertEqual(stats["output_tokens_bounds"],[2,6])
        self.assertEqual(calc["k90_estimate"],1)

    def test_exact_ninety_percent_and_conservative_coverage(self):
        windows={"estimate":(10,110),"inner":(20,100),"outer":(0,120)}
        hist={"estimate":Counter({7:10,8:89,11:1}),"inner":Counter({8:80})}
        stats,calc=w.window_stats(hist,windows,{})
        self.assertEqual(calc["k90_estimate"],8)
        self.assertEqual(stats["progress"]["fraction_at_or_above"]["8"],.9)
        self.assertAlmostEqual(stats["guaranteed_coverage_lower_bound"]["8"],2/3)

    def test_no_progress_and_empty_inner_window(self):
        windows={"estimate":(0,10),"inner":(9,5),"outer":(-1,13)}
        stats,c=w.window_stats(w.integrate({},dict(estimate=(0,10),inner=(9,5))),windows,{})
        self.assertEqual(c["k90_estimate"],0)
        self.assertEqual(stats["output_rate_bounds_tps"],[0,None])
        self.assertEqual(stats["guaranteed_coverage_lower_bound"]["8"],0)


class Responses(unittest.TestCase):
    def example(self,status="success",length=128,first=2000000,between=100000,count=2,finish="length"):
        plan=dict(request_id="x",input_tokens=length,scheduled_us=100,arrival_offset_us=0,cohort="measured")
        times=[120+first]+([] if between is None else [120+first+between])
        client=dict(status=status,scheduled_us=100,dispatch_us=110,send_us=120,finish_reason=finish,
                    chunks=[dict(at_us=t) for t in times],usage=dict(completion_tokens=count))
        return w.request(plan,client,{})

    def test_nearest_rank_and_gap_ties(self):
        self.assertEqual(w.quantile(range(1,21)),19)
        self.assertEqual(w.quantile([None,1,1,2]),2)
        self.assertEqual(w.tail_sample([1,1,2,2])["p95_us"],1)
        self.assertIsNone(w.tail_sample([10]))

    def test_ttft_length_gap_and_failures(self):
        self.assertTrue(self.example()[0]["passes"])
        self.assertEqual(self.example(first=2000001,length=2048)[1]["reason"],"ttft_only")
        self.assertTrue(self.example(length=2049,first=8000000)[0]["passes"])
        self.assertEqual(self.example(between=100001)[1]["reason"],"stream_only")
        self.assertEqual(self.example(first=8000001,between=100001)[1]["reason"],"ttft_and_stream")
        self.assertEqual(self.example(status="failure")[1]["reason"],"transport_or_incomplete")
        self.assertFalse(self.example(between=None,count=2)[0]["passes"])
        self.assertTrue(self.example(between=None,count=1,finish="stop")[0]["passes"])

    def test_partial_and_missing_stay_in_denominator(self):
        plan=dict(request_id="y",scheduled_us=10,arrival_offset_us=0,cohort="measured",input_tokens=100)
        missing,_=w.request(plan,{},None)
        stats=w.summarize([self.example()[0],self.example(status="failure")[0],missing],2000000,20)
        self.assertEqual((stats["passes"],stats["planned"],stats["goodput_rps"]),(1,3,.5))
        self.assertEqual(stats["failure_reasons"]["transport_or_incomplete"],2)
        self.assertFalse(stats["send_valid"])

    def test_unique_decoded_edges_required(self):
        engine=dict(token_ids=[1,2,3],token_times_us=[11,12,13])
        chunks=[dict(text="a",at_us=100),dict(text="bc",at_us=130)]
        decode=lambda ids:"abc"[:len(ids)]
        event=w.multi_token(chunks,engine,decode)
        self.assertEqual(event["token_ids"],[2,3])
        self.assertEqual(event["engine_commit_us"],[12,13])
        self.assertEqual(event["visible_wsl_us"],130)
        self.assertIsNone(w.multi_token(chunks,engine,lambda ids:["","a","a","abc"][len(ids)]))
        self.assertIsNone(w.multi_token(chunks,engine,lambda ids:"mismatch"))

    def test_inconsistent_evidence_is_an_error(self):
        with self.assertRaisesRegex(ValueError,"planned"):
            w.check(dict(planned=24),dict(planned=23),"score")
        with self.assertRaisesRegex(ValueError,"missing"):
            w.check(dict(progress={"window_us":2}),dict(progress={}),"score")
        with self.assertRaisesRegex(ValueError,"duplicate"):
            w.keyed([dict(request_id="x"),dict(request_id="x")])


if __name__=="__main__":
    unittest.main()
