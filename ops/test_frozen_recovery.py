"""Offline regression tests. No model, SSH, or corpus is used."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import paired_rounds as queue
import prepare_frozen as prepare
from evidence_io import publish
from select_variants import choose_high_control


class ResumeTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.runs = self.root / "runs"
        self.runs.mkdir()
        self.run = self.runs / "example"
        self.folder = self.runs / "frozen"
        self.cfg = dict(layout="A2", run_id=self.run.name, contract_sha256="abc")
        self.contract = dict(variants={"A2": {"layout":"A2"}}, start_s=40, duration_s=620,
                             timeout_s=120, lag_limit_ms=20)
        where = patch.object(queue, "ROOT", self.root)
        where.start()
        self.addCleanup(where.stop)

    def resume(self):
        return queue.run_one(self.contract,"A2",1,self.run.name,None,"abc")

    def existing(self, config=None):
        self.run.mkdir()
        (self.run/"layout.json").write_text(json.dumps(config or self.cfg))

    def test_immutable_receipt(self):
        path = self.folder/"selection.json"
        for _ in range(2):
            publish(path,b"abc")
            self.assertEqual(prepare.receipt(path),hashlib.sha256(b"abc").hexdigest())
        with self.assertRaises(ValueError):
            publish(path,b"wrong")
        self.assertEqual(path.read_bytes(),b"abc")
        path.write_bytes(b"tampered")
        with self.assertRaises(ValueError):
            prepare.receipt(path)

    def test_no_selection_after_exposure(self):
        (self.folder/"holdout-any").mkdir(parents=True)
        with patch.object(prepare,"selection") as select, self.assertRaises(ValueError):
            prepare.prepare(self.folder)
        select.assert_not_called()

    def test_resume_after_bind_failure(self):
        def sealed(args):
            prepare.save(args.out,{"choice_sha256":prepare.sha(args.choice)})
        def bind(args):
            prepare.save(args.out,dict(json.loads(args.selection.read_bytes()),selection_sha256=args.sha256))
        with patch.object(prepare,"selection",return_value={"fixed":True}) as select, \
             patch.object(prepare,"until_free"), patch.object(prepare,"verify_sources"), \
             patch.object(prepare,"seal",side_effect=sealed) as seal, \
             patch.object(prepare,"bind",side_effect=OSError("temporary")):
            with self.assertRaises(OSError):
                prepare.prepare(self.folder)
            with patch.object(prepare,"bind",side_effect=bind) as resumed:
                first = prepare.prepare(self.folder)
                self.assertEqual(first, prepare.prepare(self.folder))
            for stage in (resumed,select,seal):
                stage.assert_called_once()

    def test_cleanup_before_attempt_skip(self):
        self.existing()
        with patch.object(queue,"stop") as stop:
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError,"interrupted"):
                    self.resume()
            stop.assert_called_once_with(self.run)
        self.assertTrue((self.run/"stopped").exists())

    def test_retry_collection_under_original_id(self):
        self.existing()
        (self.run/"measure").mkdir()
        (self.run/"measure/clock-after.json").write_text("{}")
        outcome = dict(send_valid=True, matched_engine=True, goodput_rps=0,
                       drain_confirmed=False, accepted_levels=[])
        with patch.object(queue,"stop",side_effect=[OSError("unreachable"),None]), \
             patch.object(queue,"replay") as replay, patch.object(queue,"assemble",return_value=outcome):
            with self.assertRaises(OSError):
                self.resume()
            self.assertFalse((self.run/"stopped").exists())
            result = self.resume()
            replay.assert_not_called()
        self.assertEqual(result["run_id"],self.run.name)
        self.assertFalse(result["drain_confirmed"])
        self.assertFalse(result["accepted_levels"])

    def test_never_touch_mismatched_layout(self):
        self.existing(dict(self.cfg,contract_sha256="other"))
        with patch.object(queue,"stop") as stop, self.assertRaises(ValueError):
            self.resume()
        stop.assert_not_called()

    def test_journal_is_not_proof_of_a_completed_run(self):
        entry = dict(label="A2",round=1,run_id="example")
        with patch.object(queue,"launch") as launch, self.assertRaisesRegex(ValueError,"unclosed"):
            queue.check_saved(self.contract,"abc",entry,None)
        launch.assert_not_called()

    def test_missing_score_is_reassembled_without_replay(self):
        self.existing()
        (self.run/"measure").mkdir()
        (self.run/"measure/clock-after.json").write_text("{}")
        (self.run/"stopped").touch()
        outcome=dict(send_valid=True,matched_engine=True,goodput_rps=0,drain_confirmed=True,accepted_levels=[])
        entry = dict(label="A2",round=1,run_id="example",goodput=0,send_valid=True,matched_engine=True,
                     drain_confirmed=True,accepted_levels=[])
        with patch.object(queue,"replay") as replay, patch.object(queue,"assemble",return_value=outcome) as assemble:
            queue.check_saved(self.contract,"abc",entry,None)
            assemble.assert_called_once()
            with self.assertRaisesRegex(ValueError,"conflicts"):
                queue.check_saved(self.contract,"abc",dict(entry,goodput=3.0),None)
            replay.assert_not_called()

    def test_challenge_and_resume(self):
        self.run_challenges()

    def test_four_replica_challenge_and_resume(self):
        self.run_challenges(7.5)

    def test_four_replica_ten_per_second(self):
        self.run_challenges(10)

    def test_b4_development_choice(self):
        def sample(fraction, rate, paired=True):
            return dict(progress=dict(fraction_at_or_above={"64":fraction}),goodput_rps=rate,
                        send_valid=True,matched_engine=paired,drain_confirmed=True)
        self.assertEqual(choose_high_control({7.5:sample(.92,3),10:sample(.87,4)}),7.5)
        self.assertEqual(choose_high_control({7.5:sample(.92,3),10:sample(.96,4)}),10)
        self.assertEqual(choose_high_control({7.5:sample(.32,3),10:sample(.45,2)}),10)
        self.assertEqual(choose_high_control({7.5:sample(.32,3),10:sample(.94,4,False)}),7.5)
        self.assertEqual(choose_high_control({7.5:sample(.32,3,False),10:sample(.94,4,False)}),7.5)

    def run_challenges(self,extra=None):
        rates = [5,10,10,10,7.5,7.5,7.5]
        items=[]
        for rate in rates:
            path=self.root/f"input-{rate}"
            path.write_text(str(rate))
            items.append(dict(path=path.name,sha256=prepare.sha(path),offered_rps=rate))
        orders=[["A2","B"][::(-1)**i] for i in range(7)]
        contract=dict(self.contract,variants={"A1":{},"A2":{},"B":{}},manifests=items[:3],
                       challenge_manifests=items, high_load_repeats=dict(rates=rates,order=orders))
        if extra:
            contract["simple_controls"]={"B4":{}}
            contract["extra_high_control"]=dict(label="B4",rate=extra,positions=["before","after","after"])
            for slot,pos in zip((i for i,x in enumerate(rates) if x==extra),(0,2,2)):
                orders[slot].insert(pos,"B4")
        path=self.root/"contract.json"
        path.write_text(json.dumps(contract))
        args=SimpleNamespace(contract=path,sha256=prepare.sha(path),phase="challenge")
        def mockrun(_c,label,i,tag,manifest,digest):
            self.assertEqual(digest,args.sha256)
            self.assertEqual(manifest.name,items[i-1]["path"])
            return dict(round=i,label=label,run_id=tag,send_valid=True,matched_engine=True,
                        goodput=0,drain_confirmed=False,accepted_levels=[])
        with patch.object(queue,"verify_sources"), patch.object(queue,"diagnose"), \
             patch.object(queue,"run_one",side_effect=mockrun) as run, patch.object(queue,"check_saved") as checked:
            queue.execute(args)
            queue.execute(args)
        self.assertEqual(run.call_count,17 if extra else 14)
        self.assertEqual(checked.call_count,17 if extra else 14)
        batch=self.runs/("challenge-"+args.sha256[:12])
        rows=list(map(json.loads,(batch/"results.jsonl").read_text().splitlines()))
        self.assertEqual([r["label"] for r in rows],sum(orders,[]))
        self.assertEqual([r["offered_rps"] for r in rows], [v for v,order in zip(rates,orders) for _ in order])
        self.assertTrue(all(not r["accepted_levels"] for r in rows))


if __name__=="__main__":
    unittest.main()
