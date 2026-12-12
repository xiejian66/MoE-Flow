"""Recompute per-device startup memory and per-replica token capacity from raw logs."""
import argparse
import csv
from datetime import datetime, timedelta
from pathlib import Path
import re
import shlex


def startup(run):
    log = (run/"serve.log").read_text(encoding="utf-8", errors="replace")
    if (run/"launch.env").is_file():
        env = dict(line.split("=", 1) for line in (run/"launch.env").read_text().splitlines()
                   if "=" in line)
    else:
        args = shlex.split((run/"command.txt").read_text())
        is_pp = "--pipeline-parallel-size" in args
        flag = "--pipeline-parallel-size" if is_pp else "--data-parallel-size"
        env = {"layout": ("pp" if is_pp else "ep") + args[args.index(flag)+1],
               "CUDA_VISIBLE_DEVICES": log.splitlines()[1]}
    uuids = env["CUDA_VISIBLE_DEVICES"].split(",")
    origin = datetime.fromisoformat(log.splitlines()[0])
    memory = {uuid: [] for uuid in uuids}
    gpu_index = {}
    with (run/"gpus.csv").open() as f:
        for date, idx, uuid, mib, _, _ in csv.reader(f, skipinitialspace=True):
            if uuid in memory:
                t = datetime.strptime(date, "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=origin.tzinfo)
                memory[uuid].append((t, int(mib)))
                gpu_index[uuid] = int(idx)
    events = {}
    engine_ready = []
    kv = {}
    for line in log.splitlines():
        head = re.search(r"\((Worker|EngineCore)(?:_DP(\d+)_EP\d+|_DP(\d+)|_PP(\d+))? pid=\d+\) INFO (\d\d-\d\d \d\d:\d\d:\d\d)", line)
        if not head:
            continue
        kind = head[1]
        rank = int(next((g for g in head.groups()[1:4] if g is not None), "0"))
        t = datetime.strptime(f"{origin.year}-{head[5]}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=origin.tzinfo)
        if kind == "Worker":
            entry = events.setdefault(rank, {})
            load = re.search(r"Model loading took ([\d.]+) GiB memory and ([\d.]+) seconds", line)
            graph = re.search(r"Graph capturing finished in ([\d.]+) secs, took ([\d.]+) GiB", line)
            block_capacity = re.search(r"; (\d+) KV cache blocks \(([\d.]+) GiB\) fit within", line)
            if load:
                entry.update(load_gib=float(load[1]), load_s=float(load[2]), loaded=t)
            if graph:
                entry.update(capture_s=float(graph[1]), capture_gib=float(graph[2]))
            if block_capacity:
                entry.update(blocks_fit=int(block_capacity[1]), kv_gib_fit=float(block_capacity[2]))
        else:
            cache = re.search(r"GPU KV cache size: ([\d,]+) tokens", line)
            if cache:
                kv[rank] = int(cache[1].replace(",", ""))
            if "init engine (profile, create kv cache, warmup model) took" in line:
                engine_ready.append(t)
    if not engine_ready or not kv:
        raise ValueError(f"missing engine startup evidence for {run.name}")
    ready = max(engine_ready)
    def peak(uuid, stop):
        # vLLM prints whole seconds. Include NVML samples from the same second.
        return max((v for t,v in memory[uuid] if origin <= t < stop+timedelta(seconds=1)), default=None)
    for rank, uuid in enumerate(uuids):
        e = events[rank]
        pp = env["layout"] == "pp2"
        next_sample = next(((t,v) for t,v in memory[uuid] if t >= ready+timedelta(seconds=1)), (None,None))
        yield dict(run_id=run.name, layout=env["layout"], worker_rank=rank,
                   physical_index=gpu_index[uuid], uuid=uuid, model_load_gib=e["load_gib"],
                   model_load_seconds=e["load_s"], nvml_peak_through_load_mib=peak(uuid,e["loaded"]),
                   graph_capture_seconds=e.get("capture_s"), graph_capture_gib=e.get("capture_gib"),
                   nvml_peak_through_engine_init_mib=peak(uuid,ready),
                   nvml_mib_first_sample_after_init_second=next_sample[1],
                   first_after_init_sample_time=next_sample[0].isoformat() if next_sample[0] else None,
                   engine_init_from_launcher_seconds=(ready-origin).total_seconds(),
                   worker_blocks_fit_after_warmup=e.get("blocks_fit"),
                   worker_kv_gib_fit_after_warmup=e.get("kv_gib_fit"),
                   replica=0 if pp else rank, replica_kv_tokens=kv[0 if pp else rank])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [row for run in args.runs for row in startup(run)]
    with args.out.open("x", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
