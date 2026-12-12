"""Bound the constant server-minus-WSL monotonic-clock offset with /state probes."""
import argparse
import http.client
import json
import time
from urllib.parse import urlsplit
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url', default='http://127.0.0.1:18000/state')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--samples', type=int, default=7)
    p.add_argument('--clock', choices=['mono','raw'], default='mono',
                   help='Use the same WSL clock as the replay to align')
    args = p.parse_args()
    if args.samples < 1:
        p.error("at least one measured probe is required")
    parsed = urlsplit(args.url)
    if parsed.scheme != 'http' or parsed.hostname not in ('localhost','127.0.0.1','::1'):
        p.error("clock probes use the local tunnel's HTTP endpoint")
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=5)
    clock = time.CLOCK_MONOTONIC_RAW if args.clock=='raw' else time.CLOCK_MONOTONIC
    probes = []
    try:
        for i in range(args.samples+1):
            start = time.clock_gettime_ns(clock) // 1000
            conn.request("GET",parsed.path or '/')
            response = conn.getresponse()
            payload = response.read()
            end = time.clock_gettime_ns(clock) // 1000
            if response.status != 200:
                raise RuntimeError(f"clock probe returned HTTP {response.status}")
            server = json.loads(payload)['server_us']
            if i > 0:
                probes.append(dict(start_us=start, end_us=end, server_us=server,
                                   lower_us=server-end, upper_us=server-start))
    finally:
        conn.close()
    lower = max(p['lower_us'] for p in probes)
    upper = min(p['upper_us'] for p in probes)
    if lower > upper:
        raise RuntimeError('inconsistent monotonic offsets; repeat clock probes')
    with args.out.open('x', encoding='utf8') as f:
        json.dump(dict(probes=probes, clock=args.clock,
                       client_boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                       offset_us=(lower+upper)//2,
                       lower_us=lower, upper_us=upper), f, indent=2)


if __name__ == '__main__':
    main()
