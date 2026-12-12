import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from progress import journal, paced_status, snapshot


class Progress(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_one_pass_with_failed_attempt_and_low_service_quality(self):
        path = self.root/"results.jsonl"
        row = dict(contract_sha256="abc", phase="primary", round=1, label="A2",
                   run_id="original", send_valid=True, matched_engine=True, accepted_levels=[])
        failed = dict(row, run_id="retry-eligible", matched_engine=False)
        path.write_text(json.dumps(failed)+"\n"+json.dumps(row)+"\n")
        done, failures = journal(path, "abc", "primary", [["A2"]])
        self.assertEqual((done, failures), ({(1, "A2"): "original"}, 1))
        with self.assertRaises(ValueError):
            journal(path, "abcd", "primary", [["A2"]])
        with path.open("a") as f:
            f.write(json.dumps(row)+"\n")
        with self.assertRaises(ValueError):
            journal(path, "abc", "primary", [["A2"]])

    def test_changed_tunnel_never_marked_ready(self):
        trial = self.root/"S1-paced-diagnostic-01"
        trial.mkdir()
        stage = self.root/(trial.name+"-g1-static")
        stage.mkdir()
        for k in ("before", "after"):
            (stage/f"tunnel-{k}.json").write_text(json.dumps({"InvocationID": k}))
        (stage/"staged-responses.jsonl").write_text('{"status":"success"}\n'*96)
        self.assertIn("不能入选", paced_status(self.root))
        self.assertIn("0/38", snapshot(self.root))
        self.assertFalse((self.root/"frozen-01").exists())
