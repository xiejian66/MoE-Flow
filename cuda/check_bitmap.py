"""Cross-check bitmap addressing at word/chunk edges against the historical encoder."""
import argparse
import json
from itertools import groupby

import torch
from pp_codec import Codec, MODES, packet_layout, row_maps, wire_bytes


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--legacy-lib",required=True)
    cli.add_argument("--bitmap-lib",required=True)
    args=cli.parse_args()
    legacy=Codec(args.legacy_lib,"segments")
    bitmap=Codec(args.bitmap_lib,"bitmap")
    torch.manual_seed(8527)
    for rows in (31,32,33,129,4095,4096,4097,8200):
        flags=[i%2==0 if rows<200 else i%128 < 61 for i in range(rows)]
        runs=[(sum(1 for _ in g),flag) for flag,g in groupby(flags)]
        h=torch.randn((rows,2048),dtype=torch.bfloat16,device="cuda")
        r=torch.randn_like(h)
        h[:,:128]=0
        a,b=torch.empty_like(h),torch.empty_like(h)
        for mode in MODES[1:]:
            layout=packet_layout(mode,rows,runs)
            nbytes=wire_bytes(layout)
            old=torch.empty(nbytes,dtype=torch.uint8,device="cuda")
            new=torch.empty_like(old)
            legacy.launch(h,r,old,layout,split=mode=="C2")
            bitmap.launch(h,r,new,layout,split=mode=="C2")
            assert torch.equal(old,new), (mode,rows,"wire")
            legacy.launch(a,b,old,layout,unpack=True)
            expected=a.clone()
            assert torch.equal(b.view(torch.uint8),r.view(torch.uint8))
            bitmap.launch(a,b,new,layout,unpack=True)
            assert torch.equal(expected.view(torch.uint8),a.view(torch.uint8))
            assert torch.equal(r.view(torch.uint8),b.view(torch.uint8))
            print(json.dumps(dict(rows=rows,mode=mode,wire_bytes=nbytes,segments=len(layout),
                                  bitmap_chunks=len(row_maps(tuple(layout))),exact_vs_legacy=True)))


if __name__=="__main__":
    main()
