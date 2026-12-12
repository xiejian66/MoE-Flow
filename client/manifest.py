"""Build deterministic WSL workloads from pinned local Qwen files and LongBench."""
import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parents[1]
DEFAULT = Path(os.environ.get("MOE_CLIENT_HOME", Path.home() / "moe-client"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def doc_id(context):
    return hashlib.sha256("".join(context.split()).encode()).hexdigest()


def section(key):
    bucket = int(key[:8], 16) % 10
    return "development" if bucket < 6 else "validation" if bucket < 8 else "holdout"


class Chat:
    def __init__(self, directory):
        meta = json.loads((ROOT / "setup/model-manifest.json").read_text())
        expected = {m["name"]: m["sha256"] for m in meta["files"]}
        for filename in ("tokenizer.json", "tokenizer_config.json"):
            if digest(directory / filename) != expected[filename]:
                raise ValueError(f"tokenizer hash mismatch: {filename}")
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        cfg = json.loads((directory / "tokenizer_config.json").read_text())
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        self.template = env.from_string(cfg["chat_template"])

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def render(self, messages):
        return self.encode(self.template.render(messages=messages, add_generation_prompt=True))

    def fit(self, context_ids, question, target, middle=False, short_answer=False):
        def make(n):
            if n >= len(context_ids):
                ids = context_ids
            elif middle:
                head = (n + 1) // 2
                tail = n - head
                ids = context_ids[:head] + (context_ids[-tail:] if tail else [])
            else:
                ids = context_ids[:n]
            snippet = self.tokenizer.decode(ids, skip_special_tokens=False)
            if short_answer:
                # THUDM/LongBench, config/dataset2prompt.json: multifieldqa_zh.
                content = (f"阅读以下文字并用中文简短回答：\n\n{snippet}\n\n"
                           f"现在请基于上面的文章回答下面的问题，只告诉我答案，不要输出任何其他字词。\n\n问题：{question}\n回答：")
            else:
                content = f"请阅读以下文字并简要回答问题。\n{snippet}\n问题：{question}"
            message = [{"role": "user", "content": content}]
            return message, self.render(message)
        base, base_ids = make(0)
        if len(base_ids) > target:
            return base, base_ids, 0
        lo, hi = 0, min(len(context_ids), target)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if len(make(mid)[1]) <= target:
                lo = mid
            else:
                hi = mid - 1
        messages, ids = make(lo)
        return messages, ids, lo


def main(args):
    chat = Chat(args.tokenizer)
    corpus = [json.loads(line) for line in args.qa.read_text().splitlines()]
    samples = [r for r in corpus if section(doc_id(r["context"])) == args.split]
    if not samples:
        raise ValueError("empty split")
    cache = {}
    @lru_cache(maxsize=160)
    def prompt(doc, question, target):
        return chat.fit(cache[doc], question, target, args.mode == "qa", args.short_answer)
    if args.arrivals:
        arrivals = [json.loads(line) for line in args.arrivals.read_text().splitlines()]
        permitted = {"development": "calibration-", "validation": "busy-", "holdout": "holdout-"}[args.split]
        if any(not a["request_id"].startswith(permitted) for a in arrivals):
            raise ValueError("trace window/split mismatch")
    elif args.mode == "burst":
        # First build decode work with 24 short prompts and 256 outputs. Inject
        # eight long prompts while the earlier streams may still be generating.
        arrivals = [{"request_id": f"{args.split}-burst-{i}",
                     "arrival_offset_us": i*125_000 if i<24 else 3_000_000+(i-24)*100_000,
                     "input_tokens_target": 128 if i<24 else args.input_cap,
                     "output_tokens_target": args.output_cap if i<24 else min(64,args.output_cap)}
                    for i in range(32)]
    else:
        arrivals = [{"request_id": f"{args.split}-{args.mode}-{i}",
                     "arrival_offset_us": round(i * 1e6 / args.rps),
                     "input_tokens_target": args.input_cap, "output_tokens_target": args.output_cap}
                    for i in range(len(samples) if args.mode == "qa" else args.limit or 1)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        for i, arrival in enumerate(arrivals[:args.limit]):
            qa = samples[i % len(samples)]
            doc = doc_id(qa["context"])
            if doc not in cache:
                cache[doc] = chat.encode(qa["context"])
            question = qa["input"] if args.mode == "qa" else "文中主要介绍了什么？"
            target = min(args.input_cap, max(1, arrival["input_tokens_target"]))
            messages, ids, used = prompt(doc, question, target)
            if len(ids) > args.input_cap:
                raise ValueError(f"question/template exceeds input cap for {qa['_id']}")
            row = {**arrival, "messages": messages, "input_tokens": len(ids), "doc_id": doc,
                   "sample_id": qa["_id"], "source_context_tokens": len(cache[doc]),
                   "used_context_tokens": used, "max_tokens": min(args.output_cap, max(1, arrival["output_tokens_target"])),
                   "prompt_ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                   "ignore_eos": args.mode != "qa"}
            if args.mode == "qa":
                row["answers"] = qa["answers"]
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(json.dumps({"split": args.split, "documents": len({doc_id(r["context"]) for r in samples}),
                      "qas_in_split": len(samples), "qa_sha256": digest(args.qa),
                      "manifest_sha256": digest(args.out), "requests": i + 1}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--qa", type=Path, default=DEFAULT/"data/multifieldqa_zh.jsonl")
    p.add_argument("--tokenizer", type=Path, default=DEFAULT/"tokenizer")
    p.add_argument("--mode", choices=["mixed", "decode", "burst", "qa"], required=True)
    p.add_argument("--split", choices=["development", "validation", "holdout"], required=True)
    p.add_argument("--arrivals", type=Path)
    p.add_argument("--short-answer", action="store_true", help="LongBench multifieldqa_zh reference prompt")
    p.add_argument("--rps", type=float, default=1)
    p.add_argument("--limit", type=int)
    p.add_argument("--input-cap", type=int, default=4096)
    p.add_argument("--output-cap", type=int, default=256)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if (a.mode == "mixed") != bool(a.arrivals):
        p.error("mixed mode requires --arrivals, other modes use --rps")
    if a.short_answer and a.mode != "qa":
        p.error("--short-answer applies only to QA")
    if a.rps <= 0 or min(a.input_cap, a.output_cap) <= 0 or (a.limit is not None and a.limit < 1):
        p.error("caps, rates and request counts must be positive")
    main(a)
