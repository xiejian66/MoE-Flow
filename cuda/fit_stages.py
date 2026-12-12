"""Match two PP stages by the exact scheduled token ranges and fit prefill rates."""
import argparse
from collections import defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path
from statistics import median


def match(paths):
    sides = [defaultdict(list),defaultdict(list)]
    sampler = {}
    for path in paths:
        for line in path.read_text().splitlines():
            row=json.loads(line)
            if row.get("schedule") and all(entry[0].startswith("_warmup_") for entry in row["schedule"]):
                continue
            if "sample_ms" in row:
                key=(row["stage"],row["stage_step"],row["batch_id"])
                if key in sampler:
                    raise ValueError(f"duplicate sampler step {key}")
                sampler[key]=row["sample_ms"]
                continue
            sides[row["stage"]][row["batch_id"]].append(row)
    pairs=[]
    omitted=[]
    for ident in sides[0].keys() | sides[1].keys():
        x,y=sides[0][ident],sides[1][ident]
        if len(x)!=len(y):
            omitted.append({"batch_id":ident,"record_counts":[len(x),len(y)]})
            continue
        for a,b in zip(sorted(x,key=lambda r:r["stage_step"]),sorted(y,key=lambda r:r["stage_step"])):
            if any(a[k]!=b[k] for k in ("schedule","prefill_rows","decode_rows","requests")):
                omitted.append({"batch_id":ident,"reason":"stage row metadata disagrees"})
                continue
            b["sample_ms"]=sampler.get((b["stage"],b["stage_step"],b["batch_id"]))
            pairs.append((a,b))
    return sorted(pairs,key=lambda pair:pair[0]["stage_step"]),omitted


def fit(pairs):
    strata=defaultdict(list)
    for a,b in pairs:
        if a["prefill_rows"] and not a["decode_rows"]:
            fresh = all(r[1]==0 for r in a["schedule"])
            strata[(a["requests"],a["graph_mode"],b["graph_mode"],fresh)].append((a,b))
    reports=[]
    for (reqs,graph0,graph1,fresh),group in strata.items():
        by_shape=defaultdict(list)
        for a,b in group:
            by_shape[a["prefill_rows"]].append((a,b))
        shapes=sorted(by_shape)
        curves=[]
        for rank in (0,1):
            points=[]
            for size in shapes:
                vals=[p[rank]["forward_ms"] for p in by_shape[size]]
                points.append({"rows":size,"n":len(vals),"median_ms":median(vals),
                               "min_ms":min(vals),"max_ms":max(vals)})
            slopes=[(q["median_ms"]-p["median_ms"])/(q["rows"]-p["rows"])
                    for p,q in combinations(points,2)]
            slope=median(slopes) if slopes else None
            intercept=median(p["median_ms"]-slope*p["rows"] for p in points) if slopes else None
            curves.append(dict(points=points,ms_per_prompt_row=slope,intercept_ms=intercept,
                               prefill_tok_s=1000/slope if slope is not None and slope>0 else None))
        offsets=[s[1] for a,_ in group for s in a["schedule"]]
        reports.append(dict(requests=reqs,graph_modes=[graph0,graph1],fresh_prompt=fresh,pairs=len(group),unique_shapes=len(shapes),
                            prompt_rows_range=[shapes[0],shapes[-1]],
                            initial_context_range=[min(offsets),max(offsets)],stages=curves))
    # Choose the supported single-request stratum with widest shape coverage,
    # before inspecting the direction of its slopes.
    singles=[r for r in reports if r["requests"]==1 and r["fresh_prompt"] and r["unique_shapes"]>=2]
    best=max(singles,key=lambda r:(r["unique_shapes"],r["pairs"])) if singles else None
    rates=[stage["prefill_tok_s"] for stage in best["stages"]] if best else []
    return dict(scope="paired pure prefill; median slope over per-shape median stage CUDA-event times",
                prefill_stage_tok_s=rates if len(rates)==2 and all(rates) else None,
                selected_stratum={k:v for k,v in best.items() if k!="stages"} if best else None,
                strata=reports)


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("records",type=Path,nargs="+")
    cli.add_argument("--out-dir",type=Path,required=True)
    cli.add_argument("--request-contains",help="fit only calibration requests containing this ID substring")
    args=cli.parse_args()
    pairs,omitted=match(args.records)
    args.out_dir.mkdir(parents=True,exist_ok=False)
    with (args.out_dir/"paired.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["batch_id","prefill_rows","decode_rows","requests","stage0_step","stage1_step",
                    "stage0_graph","stage1_graph","stage0_gpu","stage1_gpu","stage0_physical_rows",
                    "stage1_physical_rows","stage0_forward_ms","stage1_forward_ms","stage1_sample_ms"])
        for a,b in pairs:
            w.writerow([a[k] for k in ("batch_id","prefill_rows","decode_rows","requests")]+
                       [r[k] for k in ("stage_step","graph_mode","physical_index","physical_rows","forward_ms") for r in (a,b)]+
                       [b["sample_ms"]])
    fit_pairs=[p for p in pairs if not args.request_contains or all(args.request_contains in r[0] for r in p[0]["schedule"])]
    report=fit(fit_pairs)
    stages_sampling=[b["sample_ms"] for _,b in fit_pairs if b["sample_ms"] is not None]
    report["last_stage_sample"]=dict(scope="runner.sample including output logits and sampler; outside both forward intervals",
                                     matched_steps=len(stages_sampling),
                                     median_ms=median(stages_sampling) if stages_sampling else None)
    report.update(fit_request_substring=args.request_contains,fit_matched_steps=len(fit_pairs))
    report.update(paired_steps=len(pairs),unmatched=omitted,inputs=[p.as_posix() for p in args.records])
    (args.out_dir/"fit.json").write_text(json.dumps(report,indent=2)+"\n")
