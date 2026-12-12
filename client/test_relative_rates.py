"""Exercise integral development schedules, measurement eligibility and offline resumption."""
import csv
from decimal import Decimal as D
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import relative_rates as sweep


class Sweep(unittest.TestCase):
    def test_integral_windows(self):
        for base in (".05",".1",".5","1","2","2.5","5","10"):
            for factor in (".5",".8","1","1.2","1.5"):
                r=D(base)*D(factor)
                w,d=sweep.durations(r)
                self.assertGreaterEqual(w,30)
                self.assertGreaterEqual(d,200)
                self.assertEqual(int(w*r),w*r)
                self.assertEqual(int(d*r),d*r)
                self.assertGreaterEqual(d*r,24)

    def test_criterion(self):
        score=dict(send_valid=True,matched_engine=True,drain_confirmed=True,planned=24,pass_ratio=.95,
                   server_window_duration_bounds_s=[180,192],queue_edge_bounds=dict(certified_stable=True))
        self.assertEqual(sweep.verdict(score),"passed")
        self.assertEqual(sweep.verdict({**score,"pass_ratio":.9499}),"failed")
        self.assertEqual(sweep.verdict({**score,"queue_edge_bounds":{}}),"unresolved")
        for invalid in (dict(send_valid=False),dict(matched_engine=False),dict(planned=23),
                        dict(drain_confirmed=False),dict(server_window_duration_bounds_s=[179.999,192])):
            self.assertEqual(sweep.verdict({**score,**invalid}),"invalid")

    def test_uses_prior_measurement_only_on_same_deployment(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(sweep,"RUNS",Path(temp)):
            job=dict(tag="A1-reference",lambda0="0.1",factors=["1.0"],gateway="G16",services={"main":"EP8"})
            run=sweep.RUNS/"A1-reference-clean-capacity-r0p1-01"
            engine=run/"engine"
            engine.mkdir(parents=True)
            plan=dict(sha256="manifest",warmup_s=30,window_duration_s=300,offered_rate=.1,arrivals=dict(window=30))
            score=dict(client_run_id=run.name,send_valid=True,matched_engine=True,drain_confirmed=True,planned=30,
                       pass_ratio=1.,server_window_duration_bounds_s=[292,304],queue_edge_bounds=dict(certified_stable=True),
                       manifest_sha256="manifest",workload="development",window_start_s=30,window_duration_s=300)
            for path,record in ((run/"schedule.json",plan),(engine/"score.json",score),
                (engine/"assemble-command.json",["--gateway-log","runs/G16/routes.jsonl","--tokens","runs/EP8/tokens-7.jsonl","--steps"]),
                (engine/"gateway-delivery.json",{})):
                path.write_text(json.dumps(record))
            with patch.object(sweep,"schedule",return_value=(None,plan)),patch.object(sweep,"check_idle",return_value={"drained":True}) as idle,patch.object(sweep.subprocess,"run") as execute:
                sweep.run_job(job)
                sweep.run_job(job)
                execute.assert_not_called()
                idle.assert_called_once()
            with (sweep.RUNS/"A1-reference-relative-01/summary.csv").open(encoding="utf-8-sig") as f:
                rows=list(csv.DictReader(f))
            self.assertEqual([(r["status"],r["reused"]) for r in rows],[("passed","True")])
            for changed in (dict(gateway="other"),dict(services={"main":"EP7"})):
                with self.assertRaisesRegex(ValueError,"wrong deployment"):
                    sweep.check_record(run,{**job,**changed},plan)
            with self.assertRaisesRegex(ValueError,"wrong deployment"):
                sweep.check_record(run,job,{**plan,"sha256":"not-the-manifest"})


if __name__=="__main__":
    unittest.main()
