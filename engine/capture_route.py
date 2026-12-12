"""Send one WSL diagnostic request with native expert routes enabled at model startup."""
import argparse
import json
import urllib.request
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    p.add_argument("--manifest",type=Path,default=Path("runs/client-input-v1/smoke.jsonl"))
    p.add_argument("--request-id")
    p.add_argument("--max-tokens",type=int,default=16)
    args=p.parse_args()
    args.run.mkdir(exist_ok=False,parents=True)
    row=json.loads(args.manifest.open().readline())
    body=dict(model="qwen",messages=row["messages"],max_tokens=args.max_tokens,temperature=0,
              stream=False,return_token_ids=True)
    payload=json.dumps(body,ensure_ascii=False).encode()
    request=urllib.request.Request("http://127.0.0.1:18000/v1/chat/completions",
          headers={"Content-Type":"application/json","X-Request-Id":args.request_id or args.run.name,
                   "X-Prompt-Tokens":str(row["input_tokens"])},data=payload)
    (args.run/"request.json").write_bytes(payload)
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=120) as resp:
        (args.run/"response.json").write_bytes(resp.read())

if __name__=="__main__":
    main()
