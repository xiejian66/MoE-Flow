"""Summarize per-rank GPU activity in Kineto traces. Input clocks stay rank-local."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path


def kind(name):
    if any(k in name for k in ("anonymous namespace)::unpack_kernel(", "anonymous namespace)::bitmap_unpack_kernel(")) and "__nv_bfloat16" in name:
        return "pp_unpack"
    if any(k in name for k in ("anonymous namespace)::pack_kernel<", "anonymous namespace)::bitmap_pack_kernel<")) and "__nv_bfloat16" in name:
        return "pp_pack"
    if "nccl" in name.lower():
        return "nccl"
    return "other_kernel"


def union_us(intervals):
    end = -float("inf")
    total = 0.0
    for left, right in sorted(intervals):
        if right > end:
            total += right - max(left, end)
            end = right
    return total


def load_trace(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def launch_modes(trace, full_labels=False):
    scopes = defaultdict(list)
    labels = {}
    for event in trace["traceEvents"]:
        if event.get("cat") != "user_annotation" or event.get("ph") != "X":
            continue
        name = event["name"]
        if name.startswith("pp_group_"):
            label = name.removeprefix("pp_group_")
        elif name.startswith(("pp.pack/","pp.send/","pp.recv/","pp.unpack/","pp.return/")):
            label = "/".join(name.split("/")[:2]) if not name.startswith("pp.return/") else "pp.return"
        else:
            continue
        scopes[event["pid"], event["tid"]].append((event["ts"], event["ts"]+event["dur"],
                                                   name if full_labels else label))
    if scopes:
        for event in trace["traceEvents"]:
            if event.get("cat") in ("cuda_runtime", "cuda_driver"):
                corr = event.get("args", {}).get("correlation")
                for left,right,label in scopes.get((event["pid"],event["tid"]), ()):
                    if corr is not None and left <= event["ts"] < right:
                        labels[corr] = label
    return labels


def read_trace(path, aligned=False):
    trace = load_trace(path)
    by_device = defaultdict(lambda: defaultdict(list))
    counts = Counter()
    stream_counts = Counter()
    symbols = Counter()
    mode_activity = defaultdict(Counter)
    mode_intervals = defaultdict(lambda: defaultdict(list))
    labels = launch_modes(trace)
    for item in trace["traceEvents"]:
        group = item.get("cat")
        if item.get("ph") != "X" or group not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        name = item["name"]
        args = item.get("args", {})
        device = str(args.get("device", item.get("pid", "unknown")))
        phase = kind(name) if group == "kernel" else group
        ts, dur = item["ts"], item["dur"]
        by_device[device][phase].append((ts, ts + dur))
        counts[device, phase] += 1
        stream_counts[device, str(args.get("stream", item.get("tid", "unknown")))] += 1
        if phase in ("pp_pack", "pp_unpack"):
            symbols[name] += 1
        mode = labels.get(args.get("correlation"))
        if mode:
            mode_activity[mode][phase] += 1
            mode_intervals[mode][phase].append((ts,ts+dur))
            if phase == "nccl" and args.get("dtype") in ("Byte", "UInt8", "BFloat16"):
                mode_activity[mode]["nccl_payload_bytes"] += args.get("In msg nelems",0) * (2 if args["dtype"]=="BFloat16" else 1)
    if not by_device:
        raise ValueError(f"no device activity in {path}")
    devices = {}
    for device, groups in by_device.items():
        all_ops = [iv for group in groups.values() for iv in group]
        active = union_us(all_ops)
        total = max(hi for _, hi in all_ops) - min(lo for lo, _ in all_ops)
        nccl = union_us(groups.get("nccl", []))
        other_ops = [iv for name, group in groups.items() if name != "nccl" for iv in group]
        # Can bound overlap with any other device work. Exposed time alone
        # does not establish host, dependency or critical-path causation.
        overlap = max(0.0, nccl + union_us(other_ops) - active)
        devices[device] = dict(first_to_last_us=total, active_us=active,
                               observed_idle_us=total-active, nccl_overlap_with_other_us=overlap,
                               nccl_without_other_activity_us=nccl-overlap,
                               phase_union_us={name: union_us(group) for name, group in groups.items()},
                               phase_counts={k: counts[device,k] for k in groups},
                               streams={s:n for (d,s),n in stream_counts.items() if d == device})
    summary = dict(trace=str(path), clock="each trace uses its local first-to-last activity window",
                   devices=devices, boundary_symbols=symbols, traced_calls_by_mode=dict(mode_activity),
                   attributed_phase_union_us={label:{phase:union_us(iv) for phase,iv in phases.items()}
                                              for label,phases in mode_intervals.items()})
    if aligned:
        if not trace.get("host_name") or "baseTimeNanoseconds" not in trace or len(by_device) != 1:
            raise ValueError("paired traces need one active GPU per file and host and base-time metadata")
        return summary, (trace["host_name"], trace["baseTimeNanoseconds"], next(iter(by_device.values())))
    return summary


def stage_overlap(paths):
    pairs = [read_trace(path, aligned=True) for path in paths]
    data = [piece[1] for piece in pairs]
    if data[0][0] != data[1][0]:
        raise ValueError("PP stage traces must be on the same host")
    base = min(clock for _, clock, _ in data)
    bins = []
    for _, clock, groups in data:
        shift = (clock-base)/1000
        bins.append({name:[(start+shift,end+shift) for start,end in iv] for name,iv in groups.items()})
    all_ops = [[iv for group in rank.values() for iv in group] for rank in bins]
    lo = max(min(start for start,_ in iv) for iv in all_ops)
    hi = min(max(end for _,end in iv) for iv in all_ops)
    if not lo < hi:
        raise ValueError("the first-to-last GPU windows do not overlap")
    def overlap(stages):
        clipped = [[(max(lo,a),min(hi,b)) for a,b in iv if a < hi and b > lo] for iv in stages]
        busy = list(map(union_us, clipped))
        both = max(0, sum(busy)-union_us(clipped[0]+clipped[1]))
        return dict(stage_active_us=busy, both_active_us=both, stage0_alone_us=busy[0]-both,
                    stage1_alone_us=busy[1]-both, neither_active_us=hi-lo-union_us(clipped[0]+clipped[1]))
    return dict(stages=[piece[0] for piece in pairs], host=data[0][0], base_time_ns=base,
                first_to_last_window_intersection_us=[lo,hi], window_us=hi-lo,
                any_device_activity=overlap(all_ops),
                non_nccl_non_codec_kernels=overlap([group.get("other_kernel",[]) for group in bins]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("traces", type=Path, nargs="+", help="one rank-local .pt.trace.json[.gz] per file")
    cli.add_argument("--stages", action="store_true", help="two simultaneous same-host PP0/PP1 traces, in that order")
    args = cli.parse_args()
    if args.stages and (len(args.traces) != 2 or args.traces[0].resolve() == args.traces[1].resolve()):
        cli.error("--stages requires two distinct simultaneous stage traces")
    result = stage_overlap(args.traces) if args.stages else [read_trace(p) for p in args.traces]
    print(json.dumps(result, indent=2))
