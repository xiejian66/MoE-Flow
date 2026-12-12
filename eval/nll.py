"""Teacher-forced answer likelihood, with fixed local input IDs and prompt_logprobs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import math
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "client"))
from manifest import Chat, DEFAULT


def prepare(a, chat):
    with a.manifest.open() as file:
        for i,line in enumerate(file):
            row = json.loads(line)
            # Each version receives the same question prefix and canonical first answer suffix.
            prefix = chat.render(row["messages"])
            answer = chat.encode(row["answers"][0])
            if not answer or hashlib.sha256(json.dumps(prefix).encode()).hexdigest() != row["prompt_ids_sha256"]:
                raise ValueError("empty reference or changed chat template")
            ids = prefix + answer
            rid = row["request_id"] + "-nll"
            payload = {"model":a.model,"prompt":ids,"max_tokens":1,"temperature":0,
                       "prompt_logprobs":0, "add_special_tokens":False}
            body=json.dumps(payload).encode()
            if a.request_bytes:
                (a.request_bytes/f"{i:04d}.json").write_bytes(body)
            req = urllib.request.Request(a.endpoint, data=body,
                         headers={"Content-Type":"application/json","X-Request-Id":rid,"X-Prompt-Tokens":str(len(ids))})
            rec = {"request_id":row["request_id"], "engine_request_id":rid, "doc_id":row["doc_id"],"answer_ids":answer,
                   "prefix_sha256":row["prompt_ids_sha256"],"body_sha256":hashlib.sha256(body).hexdigest(),
                   "body_bytes":len(body),"request_bytes_file":f"{i:04d}.json" if a.request_bytes else None}
            yield req, rec, ids, len(prefix), a.timeout


def score(job):
    req, rec, ids, start, timeout = job
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            result = json.load(response)
        if result["usage"]["prompt_tokens"] != len(ids):
            raise ValueError("changed reference sequence")
        table = result["choices"][0]["prompt_logprobs"]
        if len(table) != len(ids):
            raise ValueError("incomplete prompt likelihoods")
        lps = [table[i][str(ids[i])]["logprob"] for i in range(start,len(ids))]
        if any(not math.isfinite(lp) or lp > .00001 for lp in lps):
            raise ValueError("invalid logprob")
        rec.update(reference_logprobs=lps,nll_sum=-sum(lps),answer_tokens=len(lps))
    except urllib.error.HTTPError as e:
        rec["error"] = f"HTTP {e.code} {e.read(2048).decode(errors='replace')}"
    except (KeyError, TypeError, ValueError, OSError, http.client.HTTPException) as e:
        rec["error"] = f"{type(e).__name__}: {e}"
    return rec


def main(a):
    chat = Chat(a.tokenizer)
    if a.request_bytes:
        a.request_bytes.mkdir(parents=True,exist_ok=False)
    # Tokenize on one thread. Preserve the input order in the output and score each
    # reference against its own exact prefix, irrespective of response order.
    workers = getattr(a,"workers",1)
    with a.out.open("x") as out, ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = prepare(a, chat)
        for rec in (map(score,jobs) if workers == 1 else pool.map(score,jobs)):
            print(json.dumps(rec,ensure_ascii=False),file=out,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("--model",required=True)
    p.add_argument("--endpoint",default="http://127.0.0.1:18000/v1/completions")
    p.add_argument("--tokenizer",type=Path,default=DEFAULT/"tokenizer")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--request-bytes",type=Path,help="save the exact JSON HTTP body of every teacher-forced call")
    p.add_argument("--timeout",type=float,default=120)
    p.add_argument("--workers",type=int,choices=range(1,9),default=1)
    main(p.parse_args())
