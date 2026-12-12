"""Measure actual BF16 activation distortion by row phase on a saved PP boundary."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch


def sha_file(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def summarize(path):
    sample = torch.load(path, map_location="cpu", weights_only=True)
    hidden = sample["hidden"]
    if hidden.ndim != 2 or hidden.shape[1] != 2048 or hidden.dtype != torch.bfloat16:
        raise ValueError("expected BF16 rows of width 2048")
    rows = hidden.shape[0]
    logical = sample["logical_rows"]
    flags = [flag for count, flag in sample["runs"] for _ in range(count)]
    if len(flags) != rows or not 0 <= logical <= rows or any(flags[logical:]):
        raise ValueError("activation row labels disagree with logical or padded shapes")
    x = hidden.float().view(-1,16,128)
    if not torch.isfinite(x[:logical]).all():
        raise ValueError("non-finite activation in logical rows")
    scale = (x.abs().amax(dim=-1, keepdim=True) / 127).bfloat16()
    scale = torch.where(scale == 0, 1, scale).float()
    q = (x/scale).round().clamp(-127,127).to(torch.int8)
    restored = (q.float()*scale).bfloat16().float().view(rows,2048)
    error = restored-hidden.float()
    result = {}
    for name, select in (("prefill", [i for i in range(logical) if flags[i]]),
                         ("decode", [i for i in range(logical) if not flags[i]])):
        if not select:
            continue
        delta = error[select].double()
        power = float(hidden[select].double().square().sum())
        sqerr = float(delta.square().sum())
        result[name] = dict(rows=len(select), elements=delta.numel(), mae=delta.abs().mean().item(),
                            rmse=math.sqrt(sqerr/delta.numel()), max_abs=delta.abs().max().item(),
                            relative_l2=math.sqrt(sqerr/power) if power else None,
                            changed_fraction=(delta != 0).double().mean().item())
    ranked = error[:logical].abs().amax(dim=1).topk(min(5,logical)).indices.tolist()
    row_owner = [rid for rid,count in zip(sample["request_ids"],sample["scheduled_rows"]) for _ in range(count)]
    if len(row_owner) != logical:
        raise ValueError("request IDs disagree with logical rows")
    return dict(sample=path.as_posix(), sha256=sha_file(path), shape=list(hidden.shape),
                logical_rows=logical, padding_rows=rows-logical, all_hidden_int8=result,
                prefill_only_exact_decode_rows=logical-sum(flags),
                native_device_bytes=rows*8192, prefill_only_device_bytes=rows*8192-sum(flags)*2016,
                all_hidden_int8_device_bytes=rows*6176,
                top_logical_rows=[dict(row=i, request_id=row_owner[i], phase="prefill" if flags[i] else "decode",
                                       max_abs_error=error[i].abs().max().item()) for i in ranked])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("samples", type=Path, nargs="+")
    print(json.dumps([summarize(path) for path in cli.parse_args().samples], indent=2))
