"""Local, standard-library-only checks. See verify_link.py for two processes."""
from types import SimpleNamespace
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from . import install, _Finder, _patch
from .capture import profile
from .ep6 import align
from .metrics import Metrics
from .protocol import Negotiation, choose, check_batch, pack, unpack
from .report import analyze


class Array(list):
    def __getitem__(self, index):
        value = super().__getitem__(index)
        return Array(value) if isinstance(index, slice) else value

    def tolist(self):
        return list(self)


class Store(dict):
    def set(self, key, value):
        self[key] = value.encode()

    def check(self, keys):
        return all(key in self for key in keys)


class TestProtocol(unittest.TestCase):
    def setUp(self):
        self.batch = SimpleNamespace(
            req_ids=["x", "y"], num_tokens=2, num_reqs=2, num_tokens_after_padding=4,
            query_start_loc_np=Array([0, 1, 2, 2, 2]), num_scheduled_tokens=Array([1, 1]),
            has_prefill=False, num_draft_tokens=0)
        self.tensors = {k: SimpleNamespace(shape=(4, 2048), device=0, dtype="bf16",
                                          ndim=2, is_contiguous=lambda: True)
                        for k in ("hidden_states", "residual")}

    def pick(self, mode="valid"):
        return choose(self.tensors, self.batch, 1024, mode, "bf16", 0)

    def test_header(self):
        for seq in (1, 511, 512, 4096):
            for params in ((0, 0, 0), (1024, 1024, 0), (24, 19, 0xFFFFFFFF)):
                word = pack(seq, *params)
                self.assertLess(word, 2**63)
                self.assertEqual(unpack(word, seq, 1024, "valid"), params)
                with self.assertRaises(ValueError):
                    unpack(word, seq+1, 1024, "valid")
        for params in ((1, 0, 0), (1, 2, 0), (1025, 1025, 0), (1, 1, 2)):
            with self.assertRaises(ValueError):
                pack(1, *params)
        with self.assertRaises(ValueError):
            unpack(pack(5, 22, 21, 1), 5, 22, "fixed")
        with self.assertRaises(ValueError):
            unpack(pack(5, 22, 22), 5, 21, "fixed")

    def test_bilateral_boot(self):
        store = Store()
        for first, second, late, expect in (("fixed", "fixed", False, True),
                ("fixed", "fixed", True, False), ("fixed", "valid", False, False),
                (None, "fixed", False, False), ("valid", None, False, False)):
            sender = first and Negotiation(store, (0, 1), first, 128, True)
            recv = second and Negotiation(store, (0, 1), second, 128, False)
            if sender and late:
                sender.before_send(3)
            if recv:
                recv.after_recv(1)
            if sender and not late:
                sender.before_send(3)
            if recv:
                recv.after_recv(3)
            self.assertEqual(bool(sender and sender.active), expect)
            self.assertEqual(bool(recv and recv.active), expect)

    def test_live_rows(self):
        self.assertEqual(self.pick("fixed"), (4, 4, 0, None))
        packet = self.pick()[:3]
        self.assertEqual(packet[:2], (4, 2))
        check_batch(self.batch, packet)
        self.batch.req_ids.reverse()
        with self.assertRaises(RuntimeError):
            check_batch(self.batch, packet)
        self.batch.num_tokens_after_padding = 8
        self.assertEqual(self.pick()[-1], "batch")
        with self.assertRaises(RuntimeError):
            check_batch(self.batch, packet)

    def test_no_unsafe_trim(self):
        for key, value in (("has_prefill", True), ("num_draft_tokens", 1),
                           ("num_scheduled_tokens", Array([2, 0])),
                           ("query_start_loc_np", Array([0, 2, 2]))):
            with patch.object(self.batch, key, value):
                self.assertEqual(self.pick(), (4, 4, 0, None))

    def test_native_shape(self):
        for field, value, reason in (("is_contiguous", lambda: False, "layout"),
                ("shape", (4, 1024), "shape"), ("dtype", "half", "layout"),
                ("device", 1, "layout")):
            with patch.object(self.tensors["residual"], field, value):
                self.assertEqual(self.pick()[-1], reason)
        self.tensors["other"] = None
        self.assertEqual(self.pick()[-1], "keys")

    def test_import_and_patch(self):
        modules = set(sys.modules)
        with patch.dict(os.environ, MOE_LAYOUT="pp2", B1_PP_TRANSPORT="fixed"), \
                patch.object(sys, "meta_path", list(sys.meta_path)):
            install()
            install()
            self.assertEqual(sum(isinstance(f, _Finder) for f in sys.meta_path), 1)
            self.assertFalse({"torch", "vllm"} & (set(sys.modules) - modules))
        calls = []

        class Worker:
            def compile_or_warm_up_model(self):
                return 42

        mod = SimpleNamespace(BoundaryWorker=Worker, get_pp_group=lambda: 2,
                              get_tp_group=lambda: 1)
        fake = SimpleNamespace(attach=lambda obj, pp, tp: calls.append((pp, tp)))
        with patch.dict(sys.modules, {__package__ + ".runtime": fake}):
            _patch(mod)
            _patch(mod)
            worker = Worker()
            self.assertEqual(worker.compile_or_warm_up_model(), 42)
            worker.compile_or_warm_up_model()
            self.assertEqual(calls, [(2, 1)])

    def test_trace_pair(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            for rank in range(2):
                m = Metrics(rank, "valid", path, True)
                m.write(active=True)
                m.count(4, 4, 2, 0, None, True, 0, dict(
                    metadata_host_us=1, physical=4, metadata_bytes=8,
                    metadata_messages=1))
                m.out.close()
            stats = analyze(path, 3)
            self.assertEqual(stats["payload_bytes"], 16384)
            self.assertEqual(stats["metadata_messages"], 1)
            self.assertEqual(stats["trimmed_steps"], 1)
            marker = path / "pp-1.json"
            self.assertGreater(json.loads(marker.read_text())["last_trim_us"], 0)
            with Path(m.out.name).open("a") as fp:
                fp.write(json.dumps(dict(kind="forward_call", step=4))+"\n")
            with self.assertRaises(ValueError):
                analyze(path, 3)

    def test_native_trace_flat_tp1(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            files = []
            for rank in range(2):
                m = Metrics(rank, "trace", path, True)
                m.write(active=True)
                m.count(4, 0, 0, 24*8192, None, False, 0, dict(
                    metadata_host_us=1, physical=24*2048 if rank else 24,
                    metadata_bytes=None if rank else 184, metadata_messages=2))
                m.out.close()
                files.append(Path(m.out.name))
            self.assertEqual(analyze(path, 3)["legacy_flat_receives"], 1)
            recv = json.loads(files[1].read_text())
            files[1].write_text(json.dumps(dict(recv, physical=24)))
            self.assertEqual(analyze(path, 3)["legacy_flat_receives"], 0)
            for bad in (dict(physical=23*2048), dict(physical=25),
                        dict(wire_bytes=24*8192+1), dict(header=True)):
                files[1].write_text(json.dumps(dict(recv, **bad)))
                with self.assertRaisesRegex(ValueError, "PP mismatch"):
                    analyze(path, 3)
            for f in files:
                f.write_text(json.dumps(dict(json.loads(f.read_text()), header=False,
                                           wire_bytes=23*8192)))
            with self.assertRaisesRegex(ValueError, "PP mismatch"):
                analyze(path, 3)

    def test_trace_waits_by_originating_shape(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            for rank in range(2):
                m = Metrics(rank, "trace", path, True)
                m.write(active=True)
                for step, rows in ((4, 24), (5, 128)):
                    m.out.write(json.dumps(dict(
                        kind="forward_call", step=step, physical=rows, rows=0,
                        sent=0, wire_bytes=rows*8192, header=False, metadata_messages=2,
                        metadata_bytes=184, metadata_host_us=10, host_us=300,
                        begin_ns=step*1_000_000-rank*200_000))+"\n")
                if rank == 0:
                    for step in (4, 5):
                        m.out.write(json.dumps(dict(kind="feedback_consume_host",
                                                   consumed=True, step=step))+"\n")
                    event = json.dumps(dict(kind="feedback_consume", step=4, stream_ms=.2))
                    m.out.write(event+"\n")
                    sender = Path(m.out.name)
                m.out.close()
            result = analyze(path, 3, by_rows=True)
            self.assertEqual(result["rank_0"]["feedback_consume"]["missing_events"], 1)
            groups = result["by_physical_rows"]
            self.assertEqual(groups["24"]["feedback_consume"]["median"], 200)
            self.assertEqual(groups["128"]["feedback_consume"], dict(n=0))
            self.assertEqual(groups["24"]["recv_minus_send_enter_us"]["median"], -200)
            self.assertEqual(groups["24"]["both_entered_to_recv_return_us"]["median"], 100)
            with sender.open("a") as fp:
                fp.write(event+"\n")
            with self.assertRaisesRegex(ValueError, "duplicate feedback_consume"):
                analyze(path, 3)

    def test_ep6_alignment(self):
        lanes = [[(100*i+r, 100*i+20+r, ("AG", "RS")[i%2], None, None)
                  for i in range(96)] for r in range(6)]
        rows = list(align(lanes, 1))
        self.assertEqual(len(rows), 576)
        self.assertEqual(rows[0]["common_ns"], 15)
        self.assertEqual(rows[0]["skew_ns"], 5)
        lanes[1][0] = (20, 25, "AG", None, None)
        with self.assertRaises(ValueError):
            list(align(lanes, 1))

    def test_profiler_disarms_on_error(self):
        with patch(__package__ + ".capture.post") as post, \
                patch(__package__ + ".capture.complete", side_effect=[None, OSError()]):
            with self.assertRaises(OSError):
                profile("probe", [{}], 0)
            self.assertEqual([call.args[0] for call in post.call_args_list],
                             ["start_profile", "stop_profile"])


if __name__ == "__main__":
    unittest.main()
