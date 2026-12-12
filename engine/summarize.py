"""Summarize native engine startup and measured logical batches for one run."""
import argparse
import collections
import csv
import json
import re
from pathlib import Path


def lines(paths):
    for path in sorted(paths):
        with path.open() as fp:
            for line in fp:
                if line.strip():
                    yield json.loads(line)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--start-us", type=int)
    p.add_argument("--stop-us", type=int)
    args=p.parse_args()
    root=args.run
    log=(root/"serve.log").read_text(errors="replace")
    peak={}
    with (root/"gpus.csv").open() as fp:
        for row in csv.reader(fp):
            if len(row)!=6:
                continue
            gpu=int(row[1])
            peak[gpu]=max(peak.get(gpu,0),int(row[3]))
    batches=collections.Counter()
    token_count=0
    preemptions=0
    kv_max=0
    for step in lines(root.glob("steps-*.jsonl")):
        t=step["server_us"]
        if (args.start_us is not None and t<args.start_us) or (args.stop_us is not None and t>=args.stop_us):
            continue
        batches[(step["prefill_rows"],step["decode_rows"])]+=1
        preemptions+=step["preemptions"]
        kv_max=max(kv_max,step["kv_usage"])
    for req in lines(root.glob("tokens-*.jsonl")):
        token_count+=sum((args.start_us is None or t>=args.start_us) and
                         (args.stop_us is None or t<args.stop_us) for t in req["token_times_us"])
    def captures(expr):
        return sorted(set(re.findall(expr,log)))
    print(json.dumps({"run":root.name, "window_us":[args.start_us,args.stop_us],
        "startup_to_shutdown_peak_mib_sampled_1hz":peak,
        "startup_cache_sizes_tokens_distinct":captures(r"GPU KV cache size: ([0-9,]+) tokens"),
        "startup_load_gib_and_seconds":captures(r"Model loading took ([\d.]+) GiB memory and ([\d.]+) seconds"),
        "startup_kernel_lines":captures(r"\[.*?\.py:\d+\] (Using .*?(?:MoE backend|attention backend|WNA16[^\n]+))"),
        "resident_experts":list(lines(root.glob("expert-map-*.jsonl"))),
        "token_count_in_completed_records":token_count,"nonempty_steps":sum(batches.values()),
        "row_histogram":[[p,d,n] for (p,d),n in sorted(batches.items())],
        "observed_preemptions":preemptions,"observed_max_kv_fraction":kv_max if batches else None},indent=2))


if __name__=="__main__":
    main()
