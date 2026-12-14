"""Collect a short, explicit EP6 profile from a dedicated diagnostic service."""
from concurrent.futures import ThreadPoolExecutor
import json
from urllib.request import build_opener, ProxyHandler, Request


def post(path, data=None):
    body = json.dumps(data).encode() if data is not None else b""
    req = Request("http://127.0.0.1:18101/" + path, body,
                  {"Content-Type": "application/json"}, method="POST")
    with build_opener(ProxyHandler({})).open(req, timeout=300) as r:
        return r.read()


def complete(row):
    data = dict(model="qwen", messages=row["messages"], temperature=0, seed=0,
                max_tokens=256, ignore_eos=True, stream=False)
    response = json.loads(post("v1/chat/completions", data))
    usage = response["usage"]
    if usage["prompt_tokens"] != row["input_tokens"] or usage["completion_tokens"] != 256:
        raise ValueError("diagnostic request length mismatch")
    return {"id": row["request_id"], "usage": usage}


def profile(prefix, rows, delay):
    complete(rows[0])  # outside the profiler
    options = dict(profile_prefix=prefix, max_iterations=4)
    if delay:
        options["delay_iterations"] = delay
    try:
        post("start_profile", options)
        with ThreadPoolExecutor(max_workers=len(rows)) as workers:
            return list(workers.map(complete, rows))
    finally:
        post("stop_profile")
