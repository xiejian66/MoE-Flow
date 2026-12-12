"""Compare expert-parallel communication layouts at a fixed whole-machine token count."""
import json
import os
import statistics
from datetime import timedelta

import torch
import torch.distributed as dist


LAYOUTS = {
    "ep8": [list(range(8))],
    "ep7_without_gpu2": [[0, 1, 3, 4, 5, 6, 7]],
    "ep7_without_gpu1": [[0, 2, 3, 4, 5, 6, 7]],
    "ep6_plus_ep2": [[0, 3, 4, 5, 6, 7], [1, 2]],
}


def prepare(rank, members, group, total, layout):
    if layout == "ep6_plus_ep2":
        group_total = (total * 6 // 7) if len(members) == 6 else (total // 7)
    else:
        group_total = total
    size = len(members)
    assert group_total % size == 0
    rows = group_total // size
    x = torch.full((rows, 2048), float(rank + 1), dtype=torch.bfloat16,
                   device=torch.device("cuda", rank))
    gathered = x.new_empty(group_total, 2048)
    y = torch.empty_like(x)
    def run():
        dist.all_gather_into_tensor(gathered, x, group=group)
        dist.reduce_scatter_tensor(y, gathered, group=group)
    for _ in range(4):
        run()
    assert torch.all(y == ((rank + 1) * size)).item()
    return run, rows


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", timeout=timedelta(seconds=100))
    groups = {}
    for name, subgroups in LAYOUTS.items():
        for members in subgroups:
            group = dist.new_group(members, backend="nccl")
            if rank in members:
                groups[name] = (members, group)
    for total in (56, 224, 1792):
        cases, samples = {}, {}
        for name in LAYOUTS:
            if name in groups:
                members, group = groups[name]
                cases[name] = prepare(rank, members, group, total, name)
                samples[name] = []
            dist.barrier()
        names = list(LAYOUTS)
        for w in range(8):
            i = w % len(names)
            for name in names[i:] + names[:i]:
                dist.barrier()
                if name not in cases:
                    continue
                members, group = groups[name]
                step, _ = cases[name]
                dist.barrier(group=group, device_ids=[rank])
                b = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                b.record()
                for _ in range(10):
                    step()
                e.record()
                e.synchronize()
                t = torch.tensor(b.elapsed_time(e) / 10, device=torch.device("cuda",rank))
                dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
                samples[name].append(round(t.item(), 5))
        for name, (_, rows) in cases.items():
            members = groups[name][0]
            if rank == members[0]:
                print("ISOLATION", json.dumps({"layout": name, "all_tokens": total,
                      "members": members, "rows_per_rank": rows,
                      "median_ms": round(statistics.median(samples[name]), 5),
                      "samples_ms": samples[name]}), flush=True)
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
