"""Check the production W4 converter against an independent packed-word decoder."""
import json
import torch
from convert import GROUP, quantize


def cases():
    ties=torch.tensor([-7.,-2.5,-1.5,-.5,.5,1.5,2.5,7.]).repeat(GROUP//8)
    outliers=torch.linspace(-.2,.2,GROUP)
    outliers[0],outliers[-1]=-17.,11.
    return {"zero":torch.zeros(GROUP),"positive_constant":torch.ones(GROUP),
            "negative_constant":-torch.ones(GROUP),"halfway":ties,"outliers":outliers,
            "tiny":torch.tensor([-1.,1.]).repeat(GROUP//2)*1e-16,
            "asymmetric":torch.linspace(-8.,7.,GROUP)}


def main():
    torch.set_num_threads(1)
    names=cases()
    w=torch.stack(list(names.values())).to(torch.bfloat16)
    results={name:{} for name in names}
    reference=torch.tensor([-7,-2,-2,0,0,2,2,7])
    for method in ("absmax","mse"):
        packed,scales,q=quantize(w,method)
        # Each low-order nibble is a signed value biased by 8.
        shifts=4*torch.arange(8)
        decoded=(((packed.to(torch.int64).unsqueeze(-1)>>shifts)&15)-8).reshape_as(w).to(torch.int8)
        if not torch.equal(decoded,q):
            raise ValueError("packed signed nibble mismatch")
        reconstructed=decoded.float()*scales.float()
        if not torch.isfinite(reconstructed).all():
            raise ValueError("non-finite reconstructed value")
        for n,(name,original) in enumerate(zip(names,w.float())):
            if name=="zero" and (q[n].count_nonzero() or scales[n].item()!=1):
                raise ValueError("zero group must have a neutral scale and all zero values")
            if name=="halfway" and method=="absmax" and not torch.equal(q[n,:8].int(),reference):
                raise ValueError("ties-to-even mismatch for the fixed unit scale")
            error=reconstructed[n]-original
            results[name][method]={"scale":scales[n].item(),"encoded_min":q[n].min().item(),
                                  "encoded_max":q[n].max().item(),"first_eight":q[n,:8].tolist(),
                                  "first_uint32_hex":f"{packed[n,0].item()&0xffffffff:08x}",
                                  "max_abs_error":error.abs().max().item(),"mse":error.square().mean().item()}
    for name,methods in results.items():
        if methods["mse"]["mse"]>methods["absmax"]["mse"]+1e-12:
            raise ValueError(f"MSE scale search lost its baseline for {name}")
    print(json.dumps({"group_size":GROUP,"dtype":str(w.dtype),"cases":results},indent=2))


if __name__=="__main__":
    main()
