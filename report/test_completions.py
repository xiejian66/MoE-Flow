import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from completions import observations, quantile, compare


class CompletionAccounting(unittest.TestCase):
    def test_pair_counts_keep_failures_and_respect_ids(self):
        a = dict(a=10, b=None, c=0, d=None, e=0)
        b = dict(c=None, a=0, d=None, e=10, b=8)
        self.assertEqual(compare(a,b),dict(both=2,only_control=1,only_B=1,neither=1))
        with self.assertRaises(ValueError):
            compare(a,dict(b,f=4))

    def test_uses_every_planned_arrival(self):
        with TemporaryDirectory() as root:
            run=Path(root)/"test"
            d=run/"assembled"
            d.mkdir(parents=True)
            log=run/"measure/replay"
            log.mkdir(parents=True)
            (d/"score.json").write_text(json.dumps(dict(client_run_id="test",planned=3,success=2,
                manifest_sha256="sha",matched_engine=True,send_valid=True)))
            rows=[dict(request_id=str(i),status=("success" if i!=1 else "timeout"),
                       send_us=10,end_us=40-i*5) for i in range(3)]
            measured = "".join(json.dumps(r)+"\n" for r in rows)
            (d/"per-request.jsonl").write_text(measured)
            (log/"client.jsonl").write_text('{"request_id":"warmup"}\n'+measured)
            times=observations(run,3,"sha")
            self.assertEqual(times,[20,30])
            self.assertEqual(quantile(times,3,.50),30)
            self.assertIsNone(quantile(times,3,.95))
            (log/"client.jsonl").write_text(measured+measured)
            with self.assertRaises(ValueError):
                observations(run,3,"sha")
            with self.assertRaises(ValueError):
                observations(run,2,"sha")
