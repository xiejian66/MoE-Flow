"""Plot CUDA stream events from two simultaneous PP stage Kineto traces."""
import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from trace_pp import kind, launch_modes, load_trace

COLORS = {"NCCL": "#2e6686", "Encode": "#d0412e", "Decode": "#a8497d",
          "Copy / set": "#d29529", "Other kernels": "#487d58"}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("stages", nargs=2, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--title", required=True)
    cli.add_argument("--mode", help="filter a group_replay diagnostic pass by host annotation")
    cli.add_argument("--start-ms", type=float, default=0)
    cli.add_argument("--duration-ms", type=float)
    args = cli.parse_args()
    records = []
    host = None
    base = None
    for stage, path in enumerate(args.stages):
        trace = load_trace(path)
        if not trace.get("host_name") or "baseTimeNanoseconds" not in trace:
            raise ValueError("cannot align traces without host and clock metadata")
        if host is not None and host != trace["host_name"]:
            raise ValueError("different hosts")
        host = trace["host_name"]
        if base is None:
            base = trace["baseTimeNanoseconds"]
        delta_us = (trace["baseTimeNanoseconds"]-base)/1000
        modes = launch_modes(trace) if args.mode else {}
        for e in trace["traceEvents"]:
            if e.get("ph") != "X" or e.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset"):
                continue
            if args.mode and modes.get(e.get("args", {}).get("correlation")) != args.mode:
                continue
            stream = str(e["args"].get("stream", e.get("tid")))
            phase = {"nccl":"NCCL", "pp_pack":"Encode", "pp_unpack":"Decode",
                     "other_kernel":"Other kernels"}[kind(e["name"])] if e["cat"]=="kernel" else "Copy / set"
            records.append((stage, stream, phase, delta_us+e["ts"], e["dur"]))
    if {r[0] for r in records} != {0,1}:
        raise ValueError("need GPU events for both stages")
    origin = min(r[3] for r in records)
    left = args.start_ms
    right = (max(r[3]+r[4] for r in records)-origin)/1000 if args.duration_ms is None else left+args.duration_ms
    if left >= right:
        raise ValueError("empty time window")
    values = defaultdict(list)
    for stage, stream, phase, ts, dur in records:
        x = (ts-origin)/1000
        clipped_start, clipped_stop = max(x,left), min(x+dur/1000,right)
        if clipped_stop > clipped_start:
            values[(stage,stream),phase].append((clipped_start,clipped_stop-clipped_start))
    lanes = sorted({key[0] for key in values})
    fig, ax = plt.subplots(figsize=(9.2, 1.65+0.48*len(lanes)), layout="constrained")
    for (lane,phase), spans in values.items():
        y = len(lanes)-1-lanes.index(lane)
        ax.broken_barh(spans,(y-.29,.58),facecolors=COLORS[phase],edgecolors="none")
    ax.set_yticks(range(len(lanes)),[f"PP {s}   stream {st}" for s,st in reversed(lanes)])
    ax.set(xlim=(left,right),ylim=(-.55,len(lanes)-.45),xlabel="Time from first selected GPU event (ms)")
    ax.set_title(args.title,loc="left",weight="bold",fontsize=13)
    ax.set_axisbelow(True)
    ax.grid(axis="x",color="#c6cbd0",alpha=.65,linewidth=.65)
    for side in ("top","right","left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    present = {phase for _,phase in values}
    handles = [Patch(facecolor=color,label=phase) for phase,color in COLORS.items() if phase in present]
    fig.legend(handles=handles,loc="outside lower center",ncol=len(handles),frameon=False)
    fig.savefig(args.out,dpi=200)


if __name__ == "__main__":
    main()
