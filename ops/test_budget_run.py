from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import time
import unittest
from unittest.mock import patch

import budget_run as task


class ServerCutoff(unittest.TestCase):
    def test_schedule(self):
        item = {"offered_rps":7.5}
        contract = dict(server_budget=dict(primary_order=task.ORDER), manifests=[{}]*3,
                        challenge_manifests=[{}]*5+[item],
                        high_load_repeats={"order":[[]]*5+[["B","A2","B4"]]})
        self.assertEqual([r[1] for r in task.slots(contract,"primary")],
                         ["A1","A2","B","A2","B","A1","B","A1","A2"])
        self.assertEqual([r[1] for r in task.slots(contract,"challenge")],["B","A2"])
        item["offered_rps"] = 10
        with self.assertRaises(ValueError):
            task.slots(contract,"challenge")

    def test_no_retry_for_zero_passes_and_no_new_work_after_deadline(self):
        with TemporaryDirectory() as d, patch.object(task,"RUNS",Path(d)), \
                patch.object(task,"verify_sources"), patch.object(task,"check_saved"), \
                patch.object(task,"diagnose"),patch.object(task,"run_one") as run,patch("builtins.print"):
            path = Path(d)/"record"
            path.write_bytes(b"{}")
            sig = hashlib.sha256(path.read_bytes()).hexdigest()
            item = dict(path=str(path),sha256=sig,offered_rps=2.5)
            contract = dict(server_budget=dict(primary_order=task.ORDER),manifests=[item]*3)
            self.assertFalse(task.timed(contract,path,sig,"primary",time.time(),0))
            run.assert_not_called()
            run.side_effect = lambda c,label,i,tag,p,s: dict(label=label,round=i,run_id=tag,
                send_valid=tag!="formal-"+sig[:8]+"-r1-A1-t1",matched_engine=True,goodput=0)
            for _ in range(2):
                self.assertTrue(task.timed(contract,path,sig,"primary",time.time()+4000,0))
            self.assertEqual(run.call_count,10)
            journal = Path(d)/f"paired-{sig[:12]}"/"results.jsonl"
            entries = [json.loads(line) for line in journal.read_bytes().splitlines()]
            self.assertEqual(len(entries),10)
            self.assertEqual(sum(task.valid(x) is True for x in entries),9)
