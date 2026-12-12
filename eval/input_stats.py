"""Describe actual templated inputs, Azure lengths, answer caps and arrival density."""
import argparse
import csv
import hashlib
from pathlib import Path
from statistics import median
from score import load, percentile


def summarize(path):
    rows=load(path)
    actual=[r["input_tokens"] for r in rows]
    original=[r["input_tokens_target"] for r in rows]
    offsets=[r["arrival_offset_us"] for r in rows]
    intervals=[b-a for a,b in zip(offsets,offsets[1:])]
    output=[r["max_tokens"] for r in rows]
    retention=[r["used_context_tokens"]/r["source_context_tokens"] for r in rows if r["source_context_tokens"]]
    return dict(manifest=path.as_posix(),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                requests=len(rows),documents=len({r["doc_id"] for r in rows}),natural_eos=all(not r["ignore_eos"] for r in rows),
                scheduled_span_s=(offsets[-1]-offsets[0])/1e6,
                arrivals_per_second_within_first_and_last=(len(rows)-1)*1e6/(offsets[-1]-offsets[0]) if offsets[-1]>offsets[0] else None,
                median_interarrival_ms=median(intervals)/1000 if intervals else None,
                median_target_input_tokens=median(original),min_actual_input_tokens=min(actual),max_actual_input_tokens=max(actual),
                median_actual_input_tokens=median(actual),
                p95_actual_input_tokens=percentile(actual),short_inputs=sum(n<=2048 for n in actual),long_inputs=sum(n>2048 for n in actual),
                actual_input_below_target=sum(a<t for a,t in zip(actual,original)),actual_input_above_target=sum(a>t for a,t in zip(actual,original)),
                median_source_context_retained=median(retention),input_context_cropped=sum(v<1 for v in retention),
                min_output_cap=min(output),max_output_cap=max(output),median_output_cap=median(output),p95_output_cap=percentile(output),
                output_cap_below_target=sum(r["max_tokens"]<r["output_tokens_target"] for r in rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifests",type=Path,nargs="+")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    values=[summarize(path) for path in a.manifests]
    with a.out.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=values[0])
        writer.writeheader()
        writer.writerows(values)
