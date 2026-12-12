"""A small synthetic archive for checking offline table joins and rendering."""
import copy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if __package__:
    from . import build_overview as app
else:
    import build_overview as app


def fixture():
    main={"A1":{"layout":"A1"},"A2":{"layout":"A2"},"B":{"layout":"A5","policy":"backlog"}}
    controls={k:{"layout":k} for k in ("A3","A4","A5","B4")}
    contract=json.dumps(dict(variants=main,simple_controls=controls,wsl_transport={"mode":"plain"},
                             sealed_at_utc="test")).encode()
    digest=hashlib.sha256(contract).hexdigest()
    data={k+".csv":[] for k in ("frozen-schedule","frozen-attempts","acceptance","overall",
        "score-verification","delivery-stages","frozen-quality-pairs","optimization-effects")}
    variants=[*main,*controls]
    for profile,rate,count in [("steady-decode",2.5,3),("steady-decode",10,3),("mixed",2.5,1)]:
        for i in range(1,count+1):
            for j,v in enumerate(variants if rate==2.5 else ["A2","B","B4"]):
                rid=f"fixture-{profile}-{rate}-{i}-{v}"
                passed=50+i+j
                common=dict(contract_sha256=digest,variant=v,manifest_sha256=profile)
                data["frozen-schedule.csv"].append(dict(common,status="selected",selected_run_id=rid))
                r=dict(common,run_id=rid,selected="True",profile=profile,offered_rps=str(rate),
                       round=str(i),attempt="1",planned="100",success="99",passes=str(passed),
                       output_tokens_s="870",goodput_rps=str(passed/100),p95_of_request_chunk_p95_us="131000",
                       p95_of_request_itl_p95_us="86000",short_p95_ttft_us="1000000",long_p95_ttft_us="",
                       coverage_lower_k64="0.85",coverage_lower_k128="0.80",coverage_lower_k256="0.5",
                       progressing_k90_estimate="56",drain_confirmed="True",certified_queue_stable="True",
                       source="runs/example/score.json")
                data["overall.csv"].append(r)
                if v!="B":
                    pair=dict(parent=rid,child=rid.rsplit("-",1)[0]+"-B",planned="100",
                              parent_success="99",child_success="99",same_lengths="98",
                              manifest_sha256=profile,output_pct="0")
                    for m,value in zip(("engine_gap","visible_gap","visible_first","visible_total"),
                                       ("-8","-5.5","11","-19")):
                        pair.update({m+"_n":"98",m+"_faster":"61",m+"_slower":"32",m+"_pct":value})
                    data["optimization-effects.csv"].append(pair)
                data["score-verification.csv"].append(dict(run_id=rid,matched="True"))
                data["delivery-stages.csv"].append(dict(common,run_id=rid,engine_pass="99",
                                                          gateway_pass="83",wsl_pass=str(passed)))
                if profile=="steady-decode":
                    data["acceptance.csv"].append(dict(common,run_id=rid,accepted="",failed_64="delay",
                                                       passed=str(passed)))
    for v in ["A0",*variants]:
        data["frozen-quality-pairs.csv"].append(dict(contract_sha256=digest,primary="True",
            candidate=f"heldout-{digest[:8]}-{v}-t1-quality",
            baseline="" if v=="A0" else f"heldout-{digest[:8]}-A0-t1-quality",
            questions="50",documents="26",complete_pairs="50",complete_observations="50",f1="62",
            nll="1.92",delta_f1="" if v=="A0" else "0.1",delta_nll="" if v=="A0" else "0",
            within_point_tolerances="True",source="runs/example/quality.json"))
    return data,contract


def build(data,contract,**options):
    with TemporaryDirectory() as temp, patch.object(app,"read_table",side_effect=lambda p:data[p.name]):
        path=Path(temp)/"contract.json"
        path.write_bytes(contract)
        return app.payload(Path(temp),path,**options)


class Overview(unittest.TestCase):
    def test_reconcile_each_delivery_stage(self):
        obj = dict(digest="abc", data=[
            dict(id="a", v="B", profile="r2.5", round=1, n=10, ok=2, p=1),
            dict(id="b", profile="mixed")])
        event = dict(run_id="a", contract_sha256="abc", variant="B", round="1",
                     planned="10", routed="5", engine_full="4", wsl_complete="2",
                     wsl_timely="1", not_routed="5", engine_full_wsl_incomplete="2",
                     max_pause_in_admission_s="0.4")
        app.attach_admission(obj,[event])
        self.assertEqual(obj["admission"], {"a":dict(route=5,full=4,pause=.4)})
        for rows in [[], [event,event], [dict(event,engine_full="1")],
                     [dict(event,not_routed="4")], [dict(event,contract_sha256="other")],
                     [dict(event,engine_full_wsl_incomplete="0")]]:
            with self.assertRaises(ValueError):
                app.attach_admission(obj,rows)

    def test_valid(self):
        result=build(*fixture())
        self.assertEqual(len(result["data"]),37)
        self.assertEqual(len(result["effects"]),30)
        self.assertEqual(result["effects"][0]["visible_total"]["pct"],-19)
        self.assertEqual(len(result["quality"]),8)
        self.assertNotIn("__MOE_DATA__",app.render(result))

    def test_preserve_missing(self):
        data,contract=fixture()
        data["optimization-effects.csv"][0]["visible_gap_pct"]=""
        result=build(data,contract)
        self.assertEqual(result["effects"][0]["output"]["pct"],0)
        self.assertIsNone(result["effects"][0]["visible_gap"]["pct"])
        self.assertIsNone(result["data"][0]["long"])
        self.assertIsNone(result["quality"][0]["df1"])

    def test_missing_review_or_mismatched_result(self):
        data,contract=fixture()
        for name,key in (("delivery-stages.csv","wsl_pass"),("acceptance.csv","passed"),
                         ("score-verification.csv","matched"),("frozen-schedule.csv","status")):
            changed=copy.deepcopy(data)
            changed[name][0][key]="0"
            with self.assertRaises(ValueError):
                build(changed,contract)

    def test_incomplete_or_contradictory_effects(self):
        for key,value in (("parent","other"),("manifest_sha256","other"),("same_lengths","100"),
                          ("visible_gap_n","20"),("visible_first_slower","-1")):
            data,contract=fixture()
            data["optimization-effects.csv"][0][key]=value
            with self.assertRaises(ValueError):
                build(data,contract)
        data,contract=fixture()
        data["optimization-effects.csv"].append(data["optimization-effects.csv"][0])
        with self.assertRaises(ValueError):
            build(data,contract)

    def test_post_trial_recheck_is_not_a_control(self):
        data,contract=fixture()
        sample=data["overall.csv"][-1]
        recheck=dict(sample,run_id="standalone",selection_state="diagnostic_only",selected="False",
                     offered_rps=10,variant="B4",phase="transport_check",measurement_valid="True")
        data["frozen-attempts.csv"].append(recheck)
        data["score-verification.csv"].append(dict(run_id="standalone",matched="True"))
        result=build(data,contract)
        self.assertEqual((len(result["recovery"]),len(result["effects"]),result["extras"]),(1,30,0))
        recheck["variant"]="B"
        with self.assertRaises(ValueError):
            build(data,contract)


    def test_reduced_server_window_keeps_unmeasured_slots(self):
        data,original = fixture()
        parsed = json.loads(original)
        parsed.update(server_budget={"quality_order":["A0","A1","B"]},
                      manifests=[{}]*3,high_load_repeats={"order":[["B","A2"]]*3})
        contract = json.dumps(parsed).encode()
        sha = hashlib.sha256(contract).hexdigest()
        for table in data.values():
            for row in table:
                if "contract_sha256" in row:
                    row["contract_sha256"] = sha
        q = "frozen-quality-pairs.csv"
        data[q] = [row for row in data[q] if app.variant_name(row["candidate"]) in ("A0","A1","B")]
        for record in data["frozen-schedule.csv"]:
            if record["variant"] not in ("A1","A2","B"):
                record.update(selected_run_id="",status="pending")
        data["overall.csv"] = [r for r in data["overall.csv"] if r["variant"] in ("A1","A2","B")]
        result = build(data,contract)
        self.assertEqual(result["scope"]["primary"],9)
        self.assertEqual(result["scope"]["steady"],15)
        self.assertEqual(result["scope"]["missing"],19)
        data[q].pop()
        with self.assertRaises(ValueError):
            build(data,contract)
        # No paired quality file has been published in this temporary directory.
        partial = build(data,contract,allow_missing_quality=True)
        self.assertEqual(partial["scope"]["missingQuality"], ["A0","A1","B"])
        self.assertFalse(partial["quality"])


if __name__=="__main__":
    unittest.main()
