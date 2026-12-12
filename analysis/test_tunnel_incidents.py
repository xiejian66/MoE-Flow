import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if __package__:
    from . import tunnel_incidents as app, local_tcp
else:
    import tunnel_incidents as app
    import local_tcp


class TunnelIncidents(unittest.TestCase):
    def test_local_monitor_keeps_only_service_counters(self):
        lines=['ESTAB 0 1 local:9 local:10 users:(("nc",pid=8,fd=4))','     bytes_received:44',
               'ESTAB 0 0 local:10 local:9 users:(("relay",pid=16,fd=9))','     bytes_sent:44',
               'ESTAB 0 0 local:12 gateway:20 users:(("relay",pid=17,fd=9))','     bytes_received:999',
               'ESTAB 2 3 local:13 gateway:20 users:(("relay",pid=16,fd=7))',
               '     rtt:0.41/0.12 retrans:0/2 bytes_received:44']
        data=local_tcp.project_legs(lines,{8},10,20)
        self.assertEqual(data["windows"]["bytes_received"],44)
        self.assertEqual(data["windows"]["total_retrans"],2)
        self.assertEqual(data["loopback"]["send_q"],1)
        self.assertNotIn("gateway",json.dumps(data))
        self.assertEqual(local_tcp.project_legs(lines,{77},10,20),{})

    def test_whitelist(self):
        self.assertEqual(app.classify("client_loop: send disconnect: Broken pipe"),"pipe")
        self.assertEqual(app.classify("Scheduled restart job, restart counter is at 2"),"restart")
        self.assertIsNone(app.classify("connection information"))

    def test_clock_anchor_and_order(self):
        meta=dict(mono_anchor_us=100,wall_anchor_us=1000)
        rows=[dict(send_us=500,end_us=690),dict(dispatch_us=220,end_us=800)]
        self.assertEqual(app.client_span(meta,iter(rows)),(1120,1700))
        self.assertIsNone(app.client_span(meta,[]))
        with self.assertRaises(ValueError):
            app.client_span(meta,[dict(send_us=500,end_us=489)])

    def test_client_overlap_includes_warmup_and_failure_bursts_do_not(self):
        meta=dict(mono_anchor_us=0,wall_anchor_us=0)
        rows=[dict(request_id=str(i),send_us=start,end_us=stop,status="failure")
              for i,(start,stop) in enumerate([(5,20),(10,40),(20,30)])]
        stats={}
        self.assertEqual(app.client_span(meta,rows,{"1","2"},stats),(5,40))
        self.assertEqual(stats["peak_unfinished_client"],2)
        self.assertEqual(stats["peak_failures_one_second"],2)

    def test_formal_timing_does_not_change_success_or_use_other_tunnels(self):
        with TemporaryDirectory() as temp,patch.object(app,"ROOT",Path(temp)):
            replay=Path(temp)/"runs/sample/measure/replay"
            replay.mkdir(parents=True)
            meta=dict(mono_anchor_us=100,wall_anchor_us=1000,manifest_sha256="workload",
                      endpoint="http://127.0.0.1:18000/v1")
            path=replay/"client-meta.json"
            path.write_text(json.dumps(meta))
            (replay/"client.jsonl").write_text(json.dumps(dict(request_id="x",send_us=200,end_us=300,status="success"))+"\n")
            run=dict(run_id="sample",manifest_sha256="workload",phase="challenge",
                     planned="600",success="597",source="source",selected="True")
            journal=dict(start_us=0,stop_us=3000,events=[
                dict(us=n,kind="restart",local="t") for n in (1099,1100,1200,1201)])
            result=app.associate(run,journal)
            self.assertEqual(result["restarts"],2)
            self.assertEqual((result["success"],result["missing"]),(597,3))
            self.assertIsNone(app.associate(run,dict(journal,stop_us=1199)))
            with self.assertRaises(ValueError):
                app.associate(dict(run,manifest_sha256="other"),journal)
            path.write_text(json.dumps(dict(meta,endpoint="http://127.0.0.1:18001/v1")))
            self.assertIsNone(app.associate(run,journal))


if __name__=="__main__":
    unittest.main()
