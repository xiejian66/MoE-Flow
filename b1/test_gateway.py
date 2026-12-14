"""Local HTTP checks for the shared gateway, with two synthetic SSE replicas."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from design import case, route_id
from gateway_ext import build_guard, extended


class Gateway(unittest.IsolatedAsyncioTestCase):
    def test_calibration(self):
        identity = route_id("session", case("M+J+R", "long", True), "pp2")
        table = dict(identity=identity, schema=2, split_s=180, min_train=20,
                     min_val=20, usable=1)
        config = dict(mode="active", created=1, table=table)
        self.assertEqual(build_guard(config, "session", 5).mode, "active")
        for session, now in (("other", 5), ("session", 0), ("session", 86402)):
            with self.assertRaises(ValueError):
                build_guard(config, session, now)
        table["usable"] = 0
        with self.assertRaises(ValueError):
            build_guard(config, "session", 5)

    async def test_original_and_guarded(self):
        async def replica(name):
            async def gen(req):
                payload = {"choices": [{"delta": {"content": name}}]}
                return web.Response(text=f"data: {json.dumps(payload)}\n\ndata: [DONE]\n\n",
                                    content_type="text/event-stream")

            async def metrics(req):
                return web.Response(text="vllm:num_requests_waiting 0\n")

            app = web.Application()
            app.router.add_get("/metrics", metrics)
            app.router.add_post("/v1/chat/completions", gen)
            server = TestServer(app)
            await server.start_server()
            self.addAsyncCleanup(server.close)
            return server.port

        main, aux = await replica("main"), await replica("aux")
        with tempfile.TemporaryDirectory() as tmp:
            for use_guard in (False, True):
                args = SimpleNamespace(replica=[f"main,{main},3", f"aux,{aux},1"],
                                       calibration=None, policy="backlog", log=Path(tmp)/str(use_guard))
                if use_guard:
                    args.guard = build_guard({"mode": "fixed", "mapping": {"one": "aux"}}, None, 0)
                    args.policy = "b1-fixed"
                async with TestClient(TestServer(extended.make_app(args))) as client:
                    response = await client.post("/v1/chat/completions",
                        headers={"X-Request-Id": "one", "X-Prompt-Tokens": "128"},
                        json=dict(model="qwen", max_tokens=256, stream=True, ignore_eos=True))
                    self.assertEqual(response.status, 200)
                    text = await response.text()
                    self.assertIn("[DONE]", text)
                events = [json.loads(line) for line in args.log.read_text().splitlines()]
                self.assertEqual([x["event"] for x in events if x["event"] != "sample"],
                                 ["route", "first_content", "end"])
                route = next(x for x in events if x["event"] == "route")
                self.assertIn(route["replica"], text)
                self.assertEqual("guard" in route, use_guard)
                if use_guard:
                    self.assertEqual(route["replica"], "aux")


if __name__ == "__main__":
    unittest.main()
