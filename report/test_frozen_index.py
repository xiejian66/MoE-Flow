"""Test formal reporting against synthetic statuses without opening the held-out inputs."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import refresh


def write(path,content):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(content)+"\n",encoding="utf8")


class FrozenReporting(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.runs=self.root/"runs"
        self.out=self.root/"report"
        self.out.mkdir()
        (self.root/"02_实验清单.csv").write_text("ID,实验或改动,父对照\nB,Candidate,A1\n",encoding="utf8")
        self.contract=dict(variants={"A1":{"layout":"A1"},"A2":{"layout":"A2"},"B":{"layout":"A5","policy":"backlog"}},
            simple_controls={"B4":{"layout":"B4","weights":[1]*4},"S1":{"layout":"A5","policy":"backlog"}},
            manifests=[dict(sha256="primary",offered_rps=2.5)]*3,
            challenge_manifests=[dict(sha256=f"stress-{r}",offered_rps=r) for r in (5,10,10,10,7.5,7.5,7.5)],
            extra_high_control=dict(rate=7.5),
            high_load_repeats=dict(order=[["A2","B"],["B","A2"],["A2","B"],["B","A2"],
                                          ["B4","A2","B"],["B","A2","B4"],["A2","B","B4"]]),
            supplementary_manifests={k:dict(sha256=k) for k in ("low","mixed","burst")},
            supplementary_workload_protocol=dict(low_rps=1,azure_mean_rps=2.5))
        raw=json.dumps(self.contract).encode()
        self.sha=hashlib.sha256(raw).hexdigest()
        self.batch=self.runs/("paired-"+self.sha[:12])
        self.batch.mkdir(parents=True)
        (self.batch/"contract.json").write_bytes(raw)
        self.supp=self.runs/("supplementary-"+self.sha[:12])

    def append(self,label,attempt=1,round_number=1,valid=True,profile=None,error=False):
        if profile:
            rid=f"heldout-{self.sha[:8]}-{label}-t{attempt}-{profile}"
        else:
            rid=f"formal-{self.sha[:8]}-r{round_number}-{label}-t{attempt}"
            entry=dict(run_id=rid,label=label,round=round_number,manifest_sha256="primary")
            if error:
                entry["error"]="simulated unavailable service"
            else:
                entry.update(send_valid=valid,matched_engine=True)
            with (self.batch/"results.jsonl").open("a",encoding="utf8") as f:
                print(json.dumps(entry),file=f)
        if not error:
            passed=1 if label=="B" else 0
            score=dict(client_run_id=rid,workload="formal",manifest_sha256=profile or "primary",send_valid=valid,
                       matched_engine=True,pass_ratio=passed/2,goodput_rps=passed/620,drain_confirmed=True,
                       planned=2,success=2,passes=passed,window_duration_s=620,lag_limit_ms=20,
                       p95_of_request_chunk_p95_us=101000,p95_of_request_itl_p95_us=54000,output_tokens_s=100,
                       queue_edge_bounds={"certified_stable":True},server_window_duration_bounds_s=[614,626])
            write(self.runs/rid/"assembled/score.json",score)
        return rid

    def build(self):
        with patch.multiple(refresh,ROOT=self.root,RUNS=self.runs,HERE=self.out):
            refresh.main()

    def rows(self,file):
        with (self.out/file).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    def test_paired_rounds_and_failed_attempts(self):
        self.append("A1",valid=False)
        self.append("A1",attempt=2)
        self.append("B")
        self.append("A2",error=True)
        self.append("B4")
        self.build()
        self.assertEqual({r["manifest_sha256"] for r in self.rows("overall.csv")},{"primary"})
        self.assertCountEqual([r["selection_state"] for r in self.rows("frozen-attempts.csv")],
                              ["invalid_send","selected","selected","error","selected"])
        self.assertEqual(sum(r["status"]=="selected" for r in self.rows("frozen-schedule.csv")),3)
        self.assertEqual({r["paired_rounds"] for r in self.rows("frozen-paired-summary.csv")},{"1"})
        self.append("A1",round_number=2)
        self.append("B",round_number=2)
        self.build()
        self.assertEqual({r["paired_rounds"] for r in self.rows("frozen-paired-summary.csv") if r["control"]=="A1"},{"2"})

    def test_independent_b4_does_not_change_scheduled_results(self):
        first=self.append("B4")
        rid=f"B4-recheck-{self.sha[:8]}-t1"
        score=json.loads((self.runs/first/"assembled/score.json").read_bytes())
        score.update(client_run_id=rid,manifest_sha256="stress-10")
        write(self.runs/rid/"assembled/score.json",score)
        self.build()
        attempts={r["run_id"]:r for r in self.rows("frozen-attempts.csv")}
        self.assertEqual(attempts[rid]["phase"],"transport_check")
        self.assertEqual(attempts[rid]["selection_state"],"diagnostic_only")
        self.assertEqual(attempts[rid]["selected"],"False")
        self.assertEqual([r["selected_run_id"] for r in self.rows("frozen-schedule.csv") if r["status"]=="selected"],[first])

    def test_first_valid_supplementary_and_missing(self):
        low=self.append("B",profile="low")
        mixed=self.append("B",profile="mixed",valid=False)
        repeat=self.append("B",profile="low",attempt=2)
        second=self.append("B",profile="mixed",attempt=2)
        entries=[dict(run_id=r,valid=r!=mixed) for r in (low,mixed,repeat,second)]
        write(self.supp/"results.json",dict(contract_sha256=self.sha,layouts={
            "B":dict(selected=dict(low=low,mixed=second),attempts=entries,missing=["burst"])}))
        self.build()
        self.assertEqual({r["run_id"]:r["selection_state"] for r in self.rows("frozen-attempts.csv")},
                         {low:"selected",repeat:"extra_valid",mixed:"invalid_send",second:"selected"})

    def test_restarted_deployment_uses_logical_parent_id(self):
        self.append("S1")
        self.append("B")
        logical=self.append("S1",profile="burst")
        deployment=logical.removesuffix("-burst")+"-restart2"
        command=["eval/assemble.py","runs/plan.jsonl",f"runs/{logical}/measure/replay",
                 "--gateway-log",f"runs/{deployment}-gateway/routes.jsonl","--tokens",
                 f"runs/{deployment}-ep6/tokens-1.jsonl",f"runs/{deployment}-pp2/tokens-2.jsonl",
                 "--out",f"runs/{logical}/assembled"]
        write(self.runs/logical/"assembled/assemble-command.json",command)
        write(self.supp/"results.json",dict(contract_sha256=self.sha,layouts={
            "S1":dict(selected=dict(burst=logical),attempts=[dict(run_id=logical,valid=True)])}))
        self.build()
        rows=self.rows("frozen-attempts.csv")
        chosen=next(r for r in rows if r["run_id"]==logical)
        self.assertEqual((chosen["selected"],chosen["variant"],chosen["layout"]),("True","S1","A5"))
        self.assertEqual(json.loads(chosen["configuration"])["policy"],"backlog")
        self.assertTrue(any(deployment in r["recompute"] and logical in r["recompute"]
                            for r in self.rows("evidence-index.csv")))
        self.assertEqual({r["control"] for r in self.rows("frozen-paired-summary.csv")},{"S1"})

    def test_nested_quality(self):
        loss=dict(request_id="qa-0",answer_tokens=28,kept_context_tokens=4000,source_context_tokens=4350,
                  references=["a|b"],base_pred="a",pred="<br>\nb",delta_f1=-15)
        q=dict(complete_paired_questions=2,questions=2,documents=2,f1=60,nll_nats_per_token=3,
               largest_long_reference_f1_losses=[loss])
        write(self.supp/"B-vs-A0/quality-comparison.json",dict(baseline="qa/A0",candidate="qa/B",
            primary_split="holdout",by_split={"holdout":q},manifest_sha256={"holdout":"dummy"},contract_sha256=self.sha))
        self.build()
        rows=self.rows("frozen-quality-pairs.csv")
        self.assertEqual((rows[0]["baseline"],rows[0]["candidate"],rows[0]["primary"]),("A0","B","True"))
        cases=(self.out/"quality-cases.md").read_text(encoding="utf-8")
        self.assertIn("qa-0 | 28 | 4000/4350 | -15.00 | a&#124;b | a | &lt;br&gt; b",cases)

    def test_absolute_quality_reference_paths(self):
        for absolute in ("/mnt/c/example/runs/qa/A0/holdout/quality-rows.jsonl",
                         r"C:\workspace\runs\qa\A0\holdout\quality-rows.jsonl"):
            self.assertEqual(refresh.archive_path(absolute),"runs/qa/A0/holdout/quality-rows.jsonl")

    def test_separate_injection_attempts(self):
        for suffix in ("01","02","03","notes"):
            d=self.runs/f"A2-fd-injection-audit-{suffix}"
            d.mkdir()
            (d/"evidence.md").write_text("Synthetic experiment",encoding="utf-8")
        self.build()
        commands={r["run_id"]:r["recompute"] for r in self.rows("evidence-index.csv")
                  if r["run_id"].startswith("A2-fd-injection-audit-")}
        self.assertEqual(commands,{
            "A2-fd-injection-audit-01":"python analysis/injection.py A2-fd",
            "A2-fd-injection-audit-02":"python analysis/injection.py A2-fd --attempt 2",
            "A2-fd-injection-audit-03":"python analysis/injection.py A2-fd --attempt 3",
        })

    def test_challenge_rates_are_separate(self):
        challenge=self.runs/("challenge-"+self.sha[:12])
        challenge.mkdir()
        (challenge/"contract.json").write_bytes((self.batch/"contract.json").read_bytes())
        with (challenge/"results.jsonl").open("w") as f:
            for num,rate in enumerate((5,10,10,10,7.5,7.5,7.5),1):
                for name in self.contract["high_load_repeats"]["order"][num-1]:
                    rid=f"challenge-{self.sha[:8]}-r{num}-{name}-t1"
                    entry=dict(phase="challenge",run_id=rid,round=num,label=name,manifest_sha256=f"stress-{rate}",
                               send_valid=True,matched_engine=True)
                    print(json.dumps(entry),file=f)
                    write(self.runs/rid/"assembled/score.json",dict(client_run_id=rid,workload="formal",
                        manifest_sha256=f"stress-{rate}",send_valid=True,matched_engine=True,planned=2,success=2,
                        progress=dict(window_us=100,mean_progressing=69.2,peak_progressing=80,
                            duration_us_by_progressing_count={"80":46,"60":54},
                            fraction_at_or_above={"64":.46,"128":0,"256":0}),
                        guaranteed_coverage_lower_bound={"64":.4,"128":0,"256":0},
                        window_duration_s=620,passes=0,pass_ratio=0,goodput_rps=0,lag_limit_ms=20))
        self.build()
        rows=self.rows("frozen-paired-summary.csv")
        self.assertEqual({(r["offered_rps"],r["paired_rounds"]) for r in rows},{("5","1"),("10","3"),("7.5","3")})
        self.assertEqual({r["control"] for r in rows if r["offered_rps"]=="7.5"},{"A2","B4"})
        self.assertEqual({r["progressing_k90_estimate"] for r in self.rows("frozen-attempts.csv")},{"60"})
        self.assertEqual({r["round"] for r in self.rows("frozen-paired-differences.csv")
                          if r["offered_rps"]=="10" and r["metric"]=="coverage_lower_k64"},{"2","3","4"})

    def test_progressing_at_exactly_ninety_percent(self):
        for duration,count in [(89,0),(90,65),(100,65)]:
            self.assertEqual(refresh.progressing_90(dict(window_us=100,
                duration_us_by_progressing_count={"0":100-duration,"65":duration})),count)

    def test_gateway_delivery_keeps_unpaired_in_denominator(self):
        run=self.append("B")
        dest=self.runs/run/"assembled"
        argv=["eval/assemble.py","runs/dummy.jsonl",f"runs/{run}/measure/replay",
              "--gateway-log","runs/simulated-gateway/routes.jsonl","--out",f"runs/{run}/assembled"]
        write(dest/"assemble-command.json",argv)
        cats=dict(both_within_100ms=0,wsl_only_over_100ms=1,gateway_only_over_100ms=0,both_over_100ms=0)
        audit=dict(client_run_id=run,manifest_sha256="primary",planned=2,paired=1,excluded={"incomplete_stream":1},
                   **cats,gateway_p95_of_p95_us=43000,wsl_p95_of_p95_us=110000,individual_gaps=cats,matched_gap_count=1)
        write(dest/"gateway-delivery.json",audit)
        self.build()
        row=self.rows("gateway-delivery.csv")[0]
        self.assertEqual((row["planned"],row["paired"],row["wsl_only_over_100ms"]),("2","1","1"))
        self.assertTrue(any("/measure/replay" in r["recompute"] and "gateway_delivery.py" in r["recompute"]
                            for r in self.rows("evidence-index.csv")))
        write(dest/"gateway-delivery.json",{**audit,"paired":2})
        with self.assertRaisesRegex(ValueError,"accounting mismatch"):
            self.build()

    def test_calibrated_rows_share_arrivals(self):
        anchor=self.runs/"calibration.json"
        base=self.runs/"A1-example"/"score.json"
        contract=self.runs/"development-contract.json"
        write(anchor,dict(highest_observed_pass="0.1"))
        write(base,dict(pass_ratio=1.0))
        write(contract,dict(load_sweep_relative_to_measured_A1_lambda0=[1.0]))
        def sha(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()
        scores=[]
        for tag in ("A1-reference","A2-fd"):
            folder=self.runs/f"{tag}-relative-01"
            write(folder/"job.json",dict(tag=tag,lambda0="0.1",factors=["1.0"],calibration="runs/calibration.json",
                calibration_sha256=sha(anchor),calibration_score="runs/A1-example/score.json",
                calibration_score_sha256=sha(base),development_contract_sha256=sha(contract)))
            write(folder/"drained.json",dict(drained=True))
            row=dict(tag=tag,run_id=tag+"-test",manifest_sha256="same",planned=30,success=30,passes=29,send_valid=True,
                     source=f"runs/{tag}-test/engine/score.json",matched_engine=True,drain_confirmed=True,
                     status="passed",factor="1.0",lambda0="0.1",offered_rps=.1)
            scores.append(row)
            with (folder/"summary.csv").open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=row.keys())
                w.writeheader()
                w.writerow(row)
        with patch.multiple(refresh,ROOT=self.root,RUNS=self.runs):
            self.assertEqual(len(list(refresh.relative_rows(scores,lambda *args:None))),2)
            scores[-1]["manifest_sha256"]="different"
            with self.assertRaisesRegex(ValueError,"mismatched calibrated"):
                list(refresh.relative_rows(scores,lambda *args:None))

    def test_duplicate_valid_or_wrong_hash_rejected(self):
        self.append("B")
        self.append("B",attempt=2)
        with self.assertRaisesRegex(ValueError,"duplicate paired"):
            self.build()


if __name__=="__main__":
    unittest.main()
