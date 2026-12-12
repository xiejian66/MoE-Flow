import os
import json
import statistics
from datetime import timedelta
import torch
import torch.distributed as dist

rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
dev = torch.device("cuda", rank)
dist.init_process_group("nccl", device_id=dev, timeout=timedelta(seconds=70))
world = list(range(8))
# Group order is identical on every worker. Paired and four-way groups run concurrently.
layouts = [
    ("eight", [world]),
    ("two_fours", [[0, 1, 2, 3], [4, 5, 6, 7]]),
    ("four_pairs", [[0, 1], [2, 3], [4, 5], [6, 7]]),
    ("control_fast", [[0, 1, 3, 4]]),
    ("control_slow", [[0, 2, 3, 4]]),
]
for label, groups in layouts:
    my_group = None
    for ranks in groups:
        group = dist.group.WORLD if ranks == world else dist.new_group(ranks, backend="nccl")
        if rank in ranks:
            my_group, members = group, ranks
    for tokens in (1, 32, 256):
        dist.barrier(device_ids=[rank])
        if my_group is not None:
            g = len(members)
            v = torch.full((tokens, 2048), float(rank + 1), device=dev, dtype=torch.bfloat16)
            gather = torch.empty((tokens * g, 2048), device=dev, dtype=v.dtype)
            out = torch.empty_like(v)
            def once():
                dist.all_gather_into_tensor(gather, v, group=my_group)
                dist.reduce_scatter_tensor(out, gather, group=my_group)
            for _ in range(4):
                once()
            assert out[0, 0].item() == (rank + 1) * g
            measurements = []
            for _ in range(5):
                dist.barrier(group=my_group, device_ids=[rank])
                beg, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                beg.record()
                for j in range(10):
                    once()
                end.record()
                end.synchronize()
                t = torch.tensor(beg.elapsed_time(end)/10, device=dev)
                dist.all_reduce(t, op=dist.ReduceOp.MAX, group=my_group)
                measurements.append(round(t.item(), 4))
            if rank == members[0]:
                print("MOE_PROBE",json.dumps({"layout":label,"gpus":members,"tokens_per_rank":tokens,
                      "group_max_ms":measurements,"median_ms":statistics.median(measurements)}),flush=True)
        dist.barrier(device_ids=[rank])
dist.destroy_process_group()
