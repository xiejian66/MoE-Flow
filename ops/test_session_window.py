import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import bound_session as session
import likelihood_tail as tail


class SessionWindowTest(unittest.TestCase):
    def test_release_buffer_only_for_current_primary(self):
        with TemporaryDirectory() as tmp:
            file=Path(tmp)/"marker"
            for name,want in (("formal-8f42bf7a-r2-B-t1/measure",360),
                              ("formal-8f42bf7a-r2-A2-t2/measure",360),
                              ("formal-deadbeef-r2-B-t1/measure",480),
                              ("heldout-8f42bf7a-A1-t1-quality",480)):
                file.write_text(str(session.RUNS/name))
                self.assertEqual(session.remaining_for_release(file),want)

    def test_late_service_rejected(self):
        with self.assertRaises(TimeoutError):
            with tail.bounded(time.time()-1):
                self.fail("expired dispatch")

    def test_supplementary_response_identity(self):
        item=dict(request_id="x",prefix_sha256="p",body_sha256="b",answer_ids=[7],
                  doc_id="d",engine_request_id="x-nll")
        old={"x":dict(item,error="URLError")}
        with TemporaryDirectory() as tmp, patch.object(tail,"missing",return_value=("validation",{"x":item},old)):
            out=Path(tmp)
            (out/"manifest.jsonl").write_text(json.dumps(item))
            valid=dict(item,nll_sum=1.,reference_logprobs=[-1.])
            for fields in ({},{"nll_sum":-2.},{"prefix_sha256":"different"},{"answer_ids":[5]}):
                (out/"nll.jsonl").write_text(json.dumps(dict(valid,**fields)))
                if fields:
                    with self.assertRaises(ValueError):
                        tail.check("A1","digest",out)
                else:
                    self.assertEqual(tail.check("A1","digest",out)["observed"],1)
