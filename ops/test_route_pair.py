"""Offline checks of route selection, without opening a socket or a prompt file."""
import copy
import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import route_pair as pair
from gateway.serve import calibration_chat_event


def sample():
    return [dict(wave=i,side=side,n=64,negotiated=True,idle=True,ok=64,verified=6400,survived=True,
                 wsl_only_gt100ms=0 if side=="direct" else 1,
                 wsl_p95_of_p95_us=65000,first_p95_us=1400000) for i,side in enumerate(pair.ORDER,1)]


class RouteRules(unittest.TestCase):
    def test_consistent_only(self):
        rows=sample()
        self.assertEqual(pair.decide(rows)[0],"direct")
        rows[-1]["wsl_only_gt100ms"]=0
        self.assertEqual(pair.decide(rows)[0],"socks")
        rows[-1]["wsl_p95_of_p95_us"]+=1
        self.assertEqual(pair.decide(rows)[0],"direct")
        rows[0].update(ok=0,first_p95_us=None,wsl_p95_of_p95_us=None)
        self.assertEqual(pair.decide(rows)[0],"direct")

    def test_ambiguity_and_failures_retain_original(self):
        rows=sample()
        self.assertEqual(pair.decide(rows[:3])[0],"socks")
        for i,field in [(1,"survived"),(0,"idle"),(3,"negotiated"),(2,"verified"),(2,"ok"),(1,"wave")]:
            changed=copy.deepcopy(rows)
            changed[i][field]=0
            self.assertEqual(pair.decide(changed)[0],"socks")

    def test_replay_saved_frames(self):
        with TemporaryDirectory() as folder,patch.object(pair,"N",2),patch.object(pair,"protocol"):
            directory=Path(folder)
            for idx,side in enumerate(pair.ORDER,1):
                d=directory/f"wave-{idx}"
                d.mkdir()
                pair.record(d/"ssh-plain.json",dict(route=side,route_verified=True,exit_before_cleanup=None,
                    negotiated={"server->client":"none","client->server":"none"}))
                (d/"state.jsonl").write_text(json.dumps(dict(idle=True,position="before")))
                with (d/"streams.jsonl").open("w") as f:
                    for stream in range(2):
                        delay=250000 if side=="direct" else 350000
                        frames=[(delay+i*25000,base64.b64encode(calibration_chat_event(
                                 stream,i,123456789012+i*25000)).decode("ascii")) for i in range(100)]
                        row=dict(wave=idx,n=2,side=side,rep=(idx+1)//2,stream=stream,frames=frames,
                                 start_us=0,end_us=4000000,timeout=False,eof=True,http_status=200,
                                 content_type="text/event-stream")
                        print(json.dumps(row),file=f)
            self.assertEqual(pair.decide(pair.analyze(directory))[0],"direct")
            (d/"state.jsonl").write_text(json.dumps(dict(idle=False,position="before")))
            self.assertEqual(pair.decide(pair.analyze(directory))[0],"socks")


if __name__=="__main__":
    unittest.main()
