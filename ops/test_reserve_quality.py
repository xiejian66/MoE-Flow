from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from budget_run import ORDER
from reserve_quality import check_release, eligible


def trial(label, attempt=1, valid=True):
    return dict(label=label, round=1, phase="primary", contract_sha256="123456789",
                manifest_sha256="trace", run_id=f"formal-12345678-r1-{label}-t{attempt}",
                send_valid=valid, matched_engine=True, goodput=0.0, accepted_levels=[])


class QualityCheckpoint(unittest.TestCase):
    def setUp(self):
        self.contract = dict(server_budget=dict(primary_order=ORDER), manifests=[dict(sha256="trace")]*3)

    def accepted(self, rows):
        return [r["label"] for r,_ in eligible(self.contract,"123456789",rows,1)]

    def test_keeps_zero_passes_and_invalid_attempts(self):
        rows = [trial("A1",valid=False),trial("A1",2),trial("A2"),trial("B")]
        self.assertEqual(self.accepted(rows),ORDER[0])
        self.assertEqual(self.accepted([trial(v) for v in ORDER[0]]),ORDER[0])

    def test_rejects_interruption_and_replay(self):
        a, b, c = map(trial, ORDER[0])
        for rows in [[a,b], [b,a,c], [a,a,b,c], [a,b,c,c], [a,b,dict(c,manifest_sha256="other")],
                     [a,b,dict(c,error="io")], [a,b,dict(c,matched_engine=False)]]:
            with self.assertRaises(ValueError):
                self.accepted(rows)

    def test_complete_gpu_release_required(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            (root/"stopped").touch()
            gpu={str(i):2 for i in range(8)}
            def write():
                (root/"shutdown.json").write_text(json.dumps(dict(run_id=root.name,memory_used_mib=gpu)))
            write()
            check_release(root)
            gpu["2"]=5000
            write()
            with self.assertRaises(ValueError):
                check_release(root)
            del gpu["2"]
            write()
            with self.assertRaises(ValueError):
                check_release(root)
