"""Cross-check continuous decode coverage against the supply of committed tokens."""
import argparse
import json
import math
from pathlib import Path


def check(path, start, stop):
    # Every non-first commit contributes at most 100 ms of request occupancy.
    # Truncate to request end and to the window. Same-request overlap makes
    # this an upper bound even when several tokens arrive within one interval.
    span = stop-start
    if span <= 0:
        raise ValueError("invalid window")
    area = pure_commits = carry = 0
    with path.open() as f:
        for line in f:
            r=json.loads(line)
            end=r["server_end_us"]
            for t in r["token_times_us"][1:]:
                left,right=max(t,start),min(stop,end,t+100000)
                if start<=t<stop:
                    pure_commits+=1
                if right>left:
                    area+=right-left
                    carry+=int(t<start)
    return dict(window_s=span/1e6,decode_commits_in_window=pure_commits,
                earlier_commits_contributing=carry,
                upper_bound_on_mean_progressing=area/span,
                upper_bound_on_90pct_level=math.floor(area/(.9*span)),
                max_coverage={str(k):min(1,area/(k*span)) for k in (8,16,32,64,128,256)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokens",type=Path)
    p.add_argument("start_us",type=int)
    p.add_argument("stop_us",type=int)
    a=p.parse_args()
    print(json.dumps(check(a.tokens,a.start_us,a.stop_us),indent=2))
