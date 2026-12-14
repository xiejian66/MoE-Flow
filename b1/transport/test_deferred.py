"""Only local CPU state-machine tests. No worker, GPU or model imports."""
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import TestCase, main
from unittest.mock import patch

import torch

from .deferred import DeferredEdge, compatible
from .metrics import Metrics
from .protocol import pack, decode_prefix
from .verify_deferred import Runner, example


class TestDeferred(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent.parent)
        self.addCleanup(self.tmp.cleanup)
        self.device = torch.device("cpu")
        self.runner = Runner(self.device)
        self.runner.turn = 4
        self.log = []
        group = NS(ranks=[0,1], is_first_rank=False, cpu_group="cpu", device_group="payload",
                   isend_tensor_dict=None, irecv_tensor_dict=self.native)
        self.metrics = Metrics(1, "deferred_valid", self.tmp.name)
        self.edge = DeferredEdge(group, self.runner, "deferred_valid", self.metrics, None, None)
        self.edge.neg.active = True
        self.edge.step = 3
        self.edge.install()
        batch, _ = example(4,self.device)
        self.runner.execute_model_state.input_batch = batch
        self.batch = batch
        self.word = pack(4,24,*decode_prefix(batch,24))
        p = patch("torch.distributed.irecv",side_effect=self.post)
        self.addCleanup(p.stop)
        p.start()

    def post(self, tensor, src, group):
        self.log.append("post-"+group)
        def wait():
            self.log.append("wait-"+group)
            tensor.fill_(self.word if group=="cpu" else 7)
        return NS(wait=wait)

    def native(self, **kwargs):
        self.log.append("native")
        data = {"t":torch.empty(8)}
        def restore():
            self.log.append("restore")
            data["t"] = data["t"].view(2,4)
        return data,[NS(wait=lambda:self.log.append("native-wait"))],[restore]

    def test_deferred_once(self):
        out, (work,), _ = self.edge.recv()
        self.assertEqual(self.log,["post-cpu"])
        self.assertFalse(out)
        self.runner.prepare_inputs()
        self.assertEqual(self.log,["post-cpu","wait-cpu","post-payload","post-payload"])
        self.assertFalse(out)
        work.wait()
        work.wait()
        self.assertEqual(self.log[-2:],["wait-payload"]*2)
        self.assertEqual(self.metrics.record["deferred_done"],1)
        self.assertTrue(torch.all(out["hidden_states"][:22]==7))
        self.assertTrue(torch.all(out["hidden_states"][22:]==0))

    def test_native_callback_replaces_tensor(self):
        self.word=pack(4)
        out, (work,), _ = self.edge.recv()
        self.runner.prepare_inputs()
        self.assertFalse(out)
        work.wait()
        self.assertEqual(out["t"].shape,(2,4))
        self.assertEqual(self.log,["post-cpu","wait-cpu","native","native-wait","restore"])

    def test_fail_early_and_stale(self):
        _, (work,), _ = self.edge.recv()
        with self.assertRaisesRegex(RuntimeError,"before input"):
            work.wait()
        with self.assertRaisesRegex(RuntimeError,"previous deferred"):
            self.edge.recv()
        self.edge.step+=1
        with self.assertRaisesRegex(RuntimeError,"header state"):
            self.runner.prepare_inputs()

    def test_fail_sequence(self):
        self.word=pack(5,24,24)
        self.edge.recv()
        with self.assertRaisesRegex(ValueError,"sequence"):
            self.runner.prepare_inputs()
        self.assertEqual(self.log,["post-cpu","wait-cpu"])

    def test_fail_prefix(self):
        _, (work,), _ = self.edge.recv()
        self.batch.req_ids.reverse()
        with self.assertRaisesRegex(RuntimeError,"prefix"):
            self.runner.prepare_inputs()
        with self.assertRaisesRegex(RuntimeError,"unvalidated"):
            work.wait()

    def test_runner_requires_consumption(self):
        self.edge.recv()
        self.edge.execute=lambda:self.runner.prepare_inputs()
        with self.assertRaisesRegex(RuntimeError,"unconsumed"):
            self.runner.execute_model()

    def test_incompatible_lazy_dictionary(self):
        class CopyDict:
            def __init__(self,out,**kw):
                self.tensors=out.copy()
        self.assertFalse(compatible(CopyDict))

    def test_inactive_uses_native_only(self):
        self.edge.neg.active=False
        out, works, post = self.edge.recv()
        self.assertEqual(self.log,["native"])
        self.assertFalse(self.edge.pending)

    def test_trace_header_excludes_cpu_preparation(self):
        self.edge.trace=True
        self.edge.recv()
        self.runner.prepare_inputs()
        detail=self.edge.detail
        self.assertGreaterEqual(detail["header_inflight_cpu_us"],0)
        self.assertEqual(detail["metadata_host_us"],detail["header_post_us"]+detail["header_wait_us"])
        self.assertEqual(detail["metadata_messages"],1)


if __name__ == "__main__":
    main()
