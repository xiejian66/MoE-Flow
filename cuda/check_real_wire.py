"""Compare actual CUDA packet bytes for all fixed modes on captured Qwen tensors."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from check_boundary import reference
from pp_codec import Codec, MODES, packet_layout, wire_bytes


def checksum(tensor):
    # CPU tensor -> bytes through torch serialization-free buffer access.
    import ctypes
    buf=tensor.contiguous().cpu()
    return hashlib.sha256(ctypes.string_at(buf.data_ptr(),buf.numel()*buf.element_size())).hexdigest()


def check(path,codec):
    sample=torch.load(path,map_location="cpu",weights_only=True)
    h,r=sample["hidden"].cuda(),sample["residual"].cuda()
    runs=sample["runs"]
    rows,logical=len(h),sample["logical_rows"]
    mask=[flag for n,flag in runs for _ in range(n)]
    if len(mask)!=rows:
        raise ValueError(f"invalid captured shape: {path}")
    finite=torch.isfinite(h).all(dim=1).tolist()
    if not all(finite[:logical]):
        raise ValueError(f"non-finite logical hidden rows: {path}")
    details={}
    previous_wire=None
    for mode in MODES[1:]:
        flags=mask if mode=="C1" else [mode!="C0"]*rows
        spans=packet_layout(mode,rows,runs)
        wire=torch.empty(wire_bytes(spans),device=h.device,dtype=torch.uint8)
        oh,orr=torch.empty_like(h),torch.empty_like(r)
        codec.launch(h,r,wire,spans,split=mode=="C2")
        codec.launch(oh,orr,wire,spans,unpack=True)
        # Non-finite padding may have arbitrary quantization. It still
        # participates in the full C2/C3 bitwise packet comparison below.
        count=rows if all(finite) or mode in ("C0","C1") else logical
        ref,restored=reference(h[:count],r[:count],flags[:count])
        if (not torch.equal(wire[:ref.numel()],ref)
                or not torch.equal(oh[:count].view(torch.uint8),restored.view(torch.uint8))
                or not torch.equal(orr.view(torch.uint8),r.view(torch.uint8))):
            raise ValueError(f"wire/reference or restored bytes differ: {mode} {path}")
        if mode=="C2":
            previous_wire=wire
        if mode=="C3" and not torch.equal(previous_wire,wire):
            raise ValueError(f"C2/C3 payload bytes differ: {path}")
        details[mode]=dict(bytes=wire.numel(),packet_sha256=checksum(wire),reference_checked_rows=count,
                           residual_bitwise_rows=rows)
    return dict(sample=Path(*path.parts[-3:]).as_posix(),sample_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),rows=rows,
                logical_rows=logical,nonfinite_padded_rows=sum(not x for x in finite[logical:]),
                modes=details,C2_C3_bitwise_identical=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--lib",type=Path,required=True)
    cli.add_argument("samples",type=Path,nargs="+")
    args=cli.parse_args()
    codec=Codec(args.lib,backend="bitmap")
    print(json.dumps(dict(device=torch.cuda.get_device_name(),capability=torch.cuda.get_device_capability(),
                          library_sha256=hashlib.sha256(args.lib.read_bytes()).hexdigest(),
                          samples=[check(p,codec) for p in args.samples]),indent=2))
