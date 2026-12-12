"""Exercise same-layout multi-replica accounting offline before loading any model."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from layout_evidence import ownership


class B4Accounting(unittest.TestCase):
    def setUp(self):
        root=tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.services={}
        self.routes={}
        self.engine=Path(root.name)/"replay"/"engine"
        self.engine.mkdir(parents=True)
        names=["pp01","pp23","pp45","pp67"]
        for i,n in enumerate(names):
            d=Path(root.name)/n
            self.services[n]=d
            d.mkdir()
            row=dict(server_us=110,pid=i+1,step=1,replica="pp2")
            self.append(d/f"steps-{i+1}.jsonl",row)
            self.append(self.engine/"steps.jsonl",row)
        for i in range(24):
            rid=f"probe-{i}"
            name=names[int.from_bytes(hashlib.sha256(rid.encode()).digest()[:8],"little")%4]
            self.routes[rid]=name
            row=dict(request_id=rid,server_end_us=122,token_ids=[10,20],token_times_us=[112,122])
            self.append(self.services[name]/"tokens-1.jsonl",row)
            self.append(self.services[name]/"tokens-1.jsonl",dict(row,server_end_us=300))
            self.append(self.engine/"tokens.jsonl",row)

    @staticmethod
    def append(path,row):
        with path.open("a") as f:
            print(json.dumps(row),file=f)

    def check(self):
        window=dict(run=self.engine.parent,first=100,last=200,routes=self.routes,
                    quality=False,tokens={},planned=24)
        return ownership([window],self.services,True)[0]

    def test_independent_processes_and_nonoverlapping_replay(self):
        report=self.check()
        self.assertEqual(report["terminal_records"],24)
        self.assertTrue(report["all_replicas_served"])
        self.assertEqual(sum(r["committed_tokens"] for r in report["groups"].values()),48)
        self.assertEqual([r["scheduler_steps"] for r in report["groups"].values()],[1]*4)

    def test_duplicate_final_record_is_invalid(self):
        rid="probe-0"
        self.append(self.services[self.routes[rid]]/"tokens-2.jsonl",dict(request_id=rid,server_end_us=141))
        with self.assertRaisesRegex(ValueError,"duplicate final"):
            self.check()

    def test_unexpected_service_is_invalid(self):
        self.routes["probe-0"]="unexpected"
        with self.assertRaisesRegex(ValueError,"gateway and token source"):
            self.check()

    def test_duplicate_scheduler_step_is_invalid(self):
        self.append(self.engine/"steps.jsonl",dict(pid=1,step=1,replica="pp2"))
        with self.assertRaisesRegex(ValueError,"duplicate logical scheduler"):
            self.check()


if __name__=="__main__":
    unittest.main()
