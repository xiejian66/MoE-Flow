"""Check reference-only extraction, ordered writes and error preservation without a model."""
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import nll


def jobs(_, __):
    for i in range(18):
        yield i, {"request_id":str(i)}, [1, i, 10], 1, 2


def reply(index, timeout):
    if index == 5:
        raise TimeoutError("local test")
    rows = [None, {str(index): {"logprob": -0.25}}, {"10": {"logprob": -1.25}}]
    if index == 9:
        rows.pop()
    return io.BytesIO(json.dumps(dict(usage={"prompt_tokens":3},
        choices=[{"prompt_logprobs":rows}])).encode())


class ParallelReferences(unittest.TestCase):
    def test_parallel_matches_serial(self):
        with TemporaryDirectory() as d, patch.object(nll,"Chat",return_value=object()), \
                patch.object(nll,"prepare",jobs),patch.object(nll.urllib.request,"urlopen",reply):
            values = []
            for n in (1, 8):
                out = Path(d)/str(n)
                nll.main(SimpleNamespace(workers=n,out=out,request_bytes=None,tokenizer=None))
                values.append(out.read_bytes())
            self.assertEqual(*values)
            rows = [json.loads(line) for line in values[-1].splitlines()]
            self.assertEqual([r["request_id"] for r in rows],list(map(str,range(18))))
            self.assertIn("TimeoutError",rows[5]["error"])
            self.assertIn("incomplete",rows[9]["error"])
            self.assertEqual(rows[3]["nll_sum"],1.5)
