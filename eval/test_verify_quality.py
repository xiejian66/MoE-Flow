"""Offline retry verification with synthetic QA attempts."""
import json
import tempfile
from pathlib import Path
import unittest

from verify_quality import check_retries


def save(path,rows):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text("".join(json.dumps(row)+"\n" for row in rows),encoding="utf-8")


class QualityAttempts(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run=Path(tmp.name)
        self.plan={rid:dict(request_id=rid,arrival_offset_us=i*1000,doc_id=rid)
                   for i,rid in enumerate(("first","retry","failed"))}
        self.initial=[dict(request_id="first",status="success",prediction="a"),
                      dict(request_id="retry",status="timeout"),
                      dict(request_id="failed",status="error",error="HTTP 500")]
        save(self.run/"client.jsonl",self.initial)
        self.retry=self.run/"retry-client-1"
        save(self.retry/"manifest.jsonl",[dict(self.plan["retry"],arrival_offset_us=0)])
        second=dict(request_id="retry",status="success",prediction="b")
        save(self.retry/"replay/client.jsonl",[second])
        self.correct=[self.initial[0],second,self.initial[2]]
        self.merged=self.run/"client-quality-merged.jsonl"
        save(self.merged,self.correct)

    def check(self):
        return check_retries(self.run,self.plan,"client",self.merged)

    def test_retry_transport_only(self):
        self.assertEqual(self.check(),1)
        for rid in ("first","failed"):
            save(self.retry/"manifest.jsonl",[self.plan[rid]])
            with self.assertRaisesRegex(ValueError,"retry cohort"):
                self.check()

    def test_reject_substituted_output_and_changed_input(self):
        save(self.merged,[dict(self.correct[0],prediction="x"),*self.correct[1:]])
        with self.assertRaisesRegex(ValueError,"first complete"):
            self.check()
        save(self.retry/"manifest.jsonl",[dict(self.plan["retry"],doc_id="other")])
        with self.assertRaisesRegex(ValueError,"changed the question"):
            self.check()

    def test_missing_nll_and_incomplete_log(self):
        primary=[dict(request_id="first",nll_sum=1),dict(request_id="retry",nll_sum=0)]
        save(self.run/"nll.jsonl",primary)
        with (self.run/"nll.jsonl").open("a") as stream:
            stream.write('{"request_id":')
        retry=self.run/"retry-nll-1"
        save(retry/"manifest.jsonl",[self.plan["failed"]])
        final=dict(request_id="failed",nll_sum=2)
        save(retry/"nll.jsonl",[final])
        merged=self.run/"nll-quality-merged.jsonl"
        save(merged,[*primary,final])
        self.assertEqual(check_retries(self.run,self.plan,"nll",merged),1)
