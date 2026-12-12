import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import verify_delivery as check
else:
    import verify_delivery as check


class DeliveryTest(unittest.TestCase):
    def test_first_generation_summaries_use_client_fingerprint(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(check,"RUNS",Path(tmp)):
            folder=Path(tmp)/"early"
            folder.mkdir()
            (folder/"client-meta.json").write_text(json.dumps(dict(manifest_sha256="abc")))
            row=dict(run_id="early",planned="3",phase="",manifest_sha256="")
            proof=dict(run_id="early",planned_checked="3",matched="True",manifest_sha256="abc")
            def validate():
                return check.paired_counts([row],[proof],"planned","planned_checked","manifest_sha256")
            self.assertEqual(validate(),(1,3))
            row["phase"]="primary"
            with self.assertRaises(ValueError):
                validate()
            row["manifest_sha256"]="other"
            with self.assertRaises(ValueError):
                validate()

    def test_archive_detects_mutation_and_membership(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(check,"RUNS",Path(tmp)):
            p=Path(tmp)/"record"
            p.write_text("evidence")
            (Path(tmp)/"archive.sha256").write_text(check.sha(p)+"  record\n")
            self.assertEqual(check.archive()["archive_files"],1)
            p.write_text("changed")
            with self.assertRaises(ValueError):
                check.archive()
            p.write_text("evidence")
            (Path(tmp)/"extra").touch()
            with self.assertRaises(ValueError):
                check.archive()
