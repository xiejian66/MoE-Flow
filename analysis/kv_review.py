"""CPU-only K0/K1 audit. Separate arrival scoring, device windows and full cohorts."""
import argparse
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "runs"
sys.path[:0] = [str(ROOT / x) for x in ("engine","eval")]
from kv_budget import audit
from score import coverage, index, load, percentile


def read(path):
    return json.loads(path.read_bytes())


def verify_scale_source(service_rows):
    """Cross-check the deployment excerpts, local weight index and actual Triton launches."""
    source = R/"K1-ta-scale-source-01/installed.json"
    assert hashlib.sha256(source.read_bytes()).hexdigest()=="1c6829d74b86ac8087cef1144e8a38ddbb57a6dbf1ce2fd4e4a5ccd26c24112f"
    installed = read(source)
    assert installed["version"]=="0.34.0"
    lines = {Path(s["path"]).name:{r["n"]:r["text"] for r in s["lines"]} for s in installed["sources"]}
    attn,ct,ta = (lines[k] for k in ("attention.py","compressed_tensors.py","triton_attn.py"))
    assert "set_default_quant_scales(layer, register_buffer=True)" in attn[203]
    for i,kv in enumerate("kv"):
        assert f'buffer("_{kv}_scale", torch.tensor(1.0' in attn[151+i]
        assert f"layer.{kv}_scale =" in ct[1159+3*i] and "torch.ones(n_scales" in ct[1160+3*i]
        assert f'buffer("_{kv}_scale", layer.{kv}_scale.detach())' in ct[1256+i]
        assert f"layer._{kv}_scale.expand" in ta[681+i] and f"layer._{kv}_scale," in ta[847+i]
    weights = R/"A1-convert-02"
    cfg = read(weights/"config.json")["quantization_config"]
    keys = read(weights/"model.safetensors.index.json")["weight_map"]
    assert cfg["quant_method"]==installed["quant_method"]=="compressed-tensors"
    assert cfg["kv_cache_scheme"] is installed["kv_cache_scheme"] is None
    assert len(keys)==installed["checkpoint_tensors"]==55731
    assert [k for k in keys if ".self_attn." in k and "scale" in k]==installed["attention_scale_keys"]==[]
    triton = [r for r in service_rows if r["service"].startswith("K1-pp2-ta-")]
    for row in triton:
        base = R/row["service"]
        manifest = {Path(p).name:h for h,p in (l.split(maxsplit=1) for l in (base/"manifest.sha256").read_text().splitlines() if l)}
        for filename,field in (("config.json","config_sha256"),("model.safetensors.index.json","index_sha256")):
            assert installed[field]==manifest[filename]==hashlib.sha256((weights/filename).read_bytes()).hexdigest()
        assert "--calculate-kv-scales" not in (base/"command.txt").read_text()
        assert row["layers_checked"]==48 and row["k_scales"]==row["v_scales"]==[1.0]
    print(f"Verified vLLM {installed['version']} default K/V scales, {len(keys)} weight keys, {len(triton)} Triton launches")


def services(names):
    for name in sorted(names):
        base = R / name
        text = (base/"serve.log").read_text(encoding="utf8",errors="replace")
        env = dict(s.split("=",1) for s in (base/"launch.env").read_text(encoding="utf8").splitlines() if "=" in s)
        tokens, = {int(v.replace(",","")) for v in re.findall(r"GPU KV cache size: ([\d,]+) tokens",text)}
        fit = dict(re.findall(r"\(Worker_(\S+) pid=.*?; (\d+) KV cache blocks",text))
        info = audit(base) if name.startswith("K1-") else {}
        stages = info.get("stages",[])
        if stages:
            block, = {s["block_tokens"] for s in stages}
            assert tokens == info["replica_token_capacity"]
        else:
            block = tokens//min(map(int,fit.values()))
            assert block*min(map(int,fit.values())) == tokens
        def values(field):
            return sorted({v for s in stages for v in s[field]}) if stages else ""
        backend = values("backends") or sorted(set(re.findall(r"Using (\w+) attention backend",text)))
        yield dict(service=name,layout=env["layout"],backend=backend,
                   cache_dtype=env.get("MOE_K1_KV_DTYPE","auto"),budget_bytes_per_gpu=info.get("kv_budget_bytes_per_gpu","auto"),
                   available_blocks_before_group_min=fit or "",block_tokens=block,terminal_blocks=tokens//block,
                   terminal_tokens_per_replica=tokens,kv_bytes_per_stage=[s["effective_replica_bytes_per_stage"] for s in stages] or "",
                   k_scales=values("k_scales"),v_scales=values("v_scales"),layers_checked=sum(s["layers"] for s in stages),
                   illegal_memory_access="illegal memory access" in text.lower())


def window(run, events, pairing):
    e = run/"engine"
    score = read(e/"score.json")
    lo = score["server_start_us"]
    hi = score.get("server_stop_us",lo+score["progress"]["window_us"])
    steps = load(e/"steps.jsonl")
    routes = index(load(e/"routes.jsonl"))
    req = index(load(e/"per-request.jsonl"))
    tokens = index(load(e/"tokens.jsonl"))
    client_dir = run/"replay" if (run/"replay").exists() else run
    clients = index(load(client_dir/"client.jsonl"))
    assert len(req) == score["planned"] and sum(r["passes"] for r in req.values()) == score["passes"]
    assert sum(r["status"]=="success" for r in req.values())==score["success"]
    for key,field in (("client_chunk_p95_us","p95_of_request_chunk_p95_us"),("server_itl_p95_us","p95_of_request_itl_p95_us")):
        assert percentile([r[key] for r in req.values() if r[key] is not None])==score[field]
    unrouted = req.keys()-routes.keys()
    assert not any(req[k]["passes"] for k in unrouted) and tokens.keys() <= routes.keys()
    assert sum(len(t["token_ids"]) for t in tokens.values() if t["finish_reason"]=="abort")==score.get("aborted_output_tokens",0)
    assert all(len(t["token_ids"])==len(t["token_times_us"]) for t in tokens.values())
    command = read(e/"assemble-command.json")
    sources = {Path(p).parent.name for p in command if Path(p).name.startswith("tokens-")}
    if run.name.startswith("K1-triton-"):
        meta = read(client_dir/"client-meta.json")
        digest = hashlib.sha256((ROOT/meta["command"][1]).read_bytes()).hexdigest()
        assert "WSL" in meta["platform"] and digest==meta["manifest_sha256"]==score["manifest_sha256"]
        signature = (digest,{k:v["replica"] for k,v in routes.items()},set(req))
        key = re.split(r"-(?:raw|reconnect)-",run.name)[1]
        original = pairing.setdefault(key,signature)
        assert original[0]==digest and original[2]==set(req)
        assert all(original[1][k]==v for k,v in signature[1].items())
    for role in sorted({r["replica"] for r in routes.values()}):
        layout = {"main":"ep6","aux":"pp2"}.get(role,role)
        ids = [k for k,r in routes.items() if r["replica"]==role]
        planned = [req[k] for k in ids if k in req]
        all_steps = [r for r in steps if r["replica"]==layout]
        pids = {f"steps-{s['pid']}.jsonl" for s in all_steps}
        matched = {Path(p).parent.name for p in command if Path(p).name in pids}
        service, = matched or {n for n in sources if layout in n}
        measured = [r for r in all_steps if lo<=r["server_us"]<hi]
        ts = [tokens[k] for k in ids if k in tokens and tokens[k]["token_times_us"]]
        aborts = [tokens[k] for k in ids if k in tokens and tokens[k]["finish_reason"]=="abort"]
        failed = [clients[k] for k in ids if k in clients and clients[k]["status"]!="success"]
        n = sum(len(r["token_ids"]) for r in ts)
        committed = sum(lo<=t<hi for r in ts for t in r["token_times_us"])
        complete = not failed and len(ts)==len(ids) and all(r["finish_reason"] in ("length","stop") for r in ts)
        pre = sum(r["prefill_rows"] for r in all_steps)
        dec = sum(r["decode_rows"] for r in all_steps)
        prompt = sum(routes[k]["input_tokens"] for k in ids)
        extra = dec-(n-len(ts)) if complete else None
        active = span = drain_s = live_s = live_itl = None
        if ts:
            start = min(t["token_times_us"][0] for t in ts)
            end = max(t["token_times_us"][-1] for t in ts)
            span = (end-start)/1e6
            if end>start:
                active = coverage(ts,start,end+1,LIMIT,[8,32])
        if complete and not unrouted and "kv-long" in run.name:
            drain_s = (max(t["server_end_us"] for t in ts)-min(routes[k]["server_us"] for k in ids))/1e6
            left = max(t["token_times_us"][1] for t in ts)
            right = min(t["token_times_us"][-1] for t in ts)
            live_s = max(0,right-left)/1e6
            if live_s:
                gaps = [percentile([b-a for a,b in zip(t["token_times_us"],t["token_times_us"][1:])
                                    if left<=a<=b<=right]) for t in ts]
                if all(g is not None for g in gaps):
                    live_itl = percentile(gaps)/1000
        for s in all_steps:
            excess = s["decode_rows"]-s["decode_requests"]
            if s["preemptions"] or excess>0:
                events.append(dict(run=run.name,layout=layout,pid=s["pid"],step=s["step"],server_us=s["server_us"],
                                   in_score_window=lo<=s["server_us"]<hi,preemptions=s["preemptions"],
                                   extra_decode_rows=excess,running=s["running"],waiting=s["waiting"],kv_fraction=s["kv_usage"]))
        if complete and not unrouted and "kv-long" in run.name:
            assert sum(s["decode_requests"] for s in all_steps)==n-len(ts)
            assert pre-prompt>=0 and extra>=0
        def peak(rows,key):
            return max((r[key] for r in rows),default=None)
        def p95_ms(key):
            v = percentile([r[key] for r in planned if r[key] is not None])
            return v/1000 if v is not None else None
        yield dict(run=run.name,layout=layout,service=service,host_planned=score["planned"],host_success=score["success"],
                   host_visible_p95_of_p95_us=score["p95_of_request_chunk_p95_us"],
                   host_itl_p95_of_p95_us=score["p95_of_request_itl_p95_us"],host_window_tps=score["output_tokens_s"],
                   host_unrouted=len(unrouted),host_passed=score["passes"],planned=len(planned),
                   success=sum(r["status"]=="success" for r in planned),passed=sum(r["passes"] for r in planned),
                   ttft_p95_ms=p95_ms("ttft_us"),visible_p95_of_p95_ms=p95_ms("client_chunk_p95_us"),
                   server_itl_p95_of_p95_ms=p95_ms("server_itl_p95_us"),send_valid=score["send_valid"],
                   score_server_s=(hi-lo)/1e6,window_tokens=committed,window_kv_peak=peak(measured,"kv_usage"),
                   window_preemptions=sum(s["preemptions"] for s in measured),window_steps=len(measured),
                   cohort_routed=len(ids),cohort_token_records=len(ts),cohort_committed_tokens=n,
                   cohort_abort_records=len(aborts),cohort_abort_tokens=sum(len(t["token_ids"]) for t in aborts),
                   cohort_success_tokens=sum(len(tokens[k]["token_ids"]) for k in ids if k in tokens and
                                             k in clients and clients[k]["status"]=="success"),
                   failed_with_visible_text=sum(any(c["text"] for c in x["chunks"]) for x in failed),
                   long_route_to_end_s=drain_s,long_output_tps=n/drain_s if drain_s else None,
                   long_all_streams_overlap_s=live_s,long_overlap_itl_p95_of_p95_ms=live_itl,
                   cohort_first_to_last_commit_s=span,cohort_peak_progress=active and active["peak_progressing"],
                   cohort_fraction_ge8=active and active["fraction_at_or_above"]["8"],
                   cohort_fraction_ge32=active and active["fraction_at_or_above"]["32"],
                   cohort_peak_running=peak(all_steps,"running"),cohort_peak_waiting=peak(all_steps,"waiting"),
                   cohort_peak_kv=peak(all_steps,"kv_usage"),cohort_preemptions=sum(s["preemptions"] for s in all_steps),
                   cohort_input_tokens=prompt,scheduled_prefill=pre,extra_prefill=pre-prompt if complete else None,
                   scheduled_decode=dec,extra_decode=extra,manifest_sha256=score["manifest_sha256"])


LIMIT = 100_000


def attention(folder):
    stats = read(folder/"comparison.json")
    if "matched" in stats:
        with (folder/"decode-attention.csv").open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        cohorts = list(dict.fromkeys(r["cohort"] for r in rows))
        labels = [key for key in stats if key!="matched"]
        for rec in stats["matched"]:
            for cohort,label in zip(cohorts,labels,strict=True):
                subset = [r for r in rows if r["cohort"]==cohort and all(
                    r[k]==str(rec[k]) for k in ("stage","logical","physical","graph"))]
                expected = rec[label]
                assert len(subset)==expected["steps"]
                attn,forward = [median(float(r[k]) for r in subset) for k in ("attention_ms","forward_ms")]
                fraction = median(float(r["attention_ms"])/float(r["forward_ms"]) for r in subset)
                assert (attn,forward,fraction)==(expected["attention_median_ms"],expected["forward_median_ms"],
                                               expected["median_attention_fraction"])
                yield [folder.name,cohort,label,rec["stage"],rec["graph"],rec["logical"],rec["physical"],
                       len(subset),attn,forward,fraction,"",min(int(r["min_context"]) for r in subset),
                       max(int(r["max_context"]) for r in subset)]
    else:
        with (folder/"decode-scopes.csv").open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        for n in stats["matched_request_counts_per_rank"]:
            for label in ("short","long"):
                cohort = stats[label]["diagnostic"]
                subset = [r for r in rows if r["diagnostic"]==cohort and int(r["requests"])==int(n)]
                expected = stats[label]["scopes_by_requests"][str(n)]
                assert len(subset)==expected["n_scopes"]
                vals = [median(float(r[k]) for r in subset) for k in ("attention_ms","scope_ms","attention_fraction","transport_ms")]
                assert vals==[expected[k] for k in ("attention_ms","scope_ms","attention_fraction","transport_ms")]
                yield [folder.name,cohort,label,"EP","",n,"",len(subset),*vals,"",""]


def quality(folder):
    rows = index(load(folder/"quality-rows.jsonl"))
    nll = index(load(folder/"nll.jsonl"))
    clients = index(load(folder/"client.jsonl"))
    routes = read(folder/"aux-routes.json")
    assert routes["matched"] and routes["expected_name"]=="aux"
    assert len({r["doc_id"] for r in rows.values()})==len(rows)
    errors = []
    for k,r in rows.items():
        q = nll[k]
        assert q["answer_ids"]==r["answer_ids"] and q["prefix_sha256"]==r["prefix_sha256"]
        assert r["prediction"]=="".join(c["text"] for c in clients[k]["chunks"])
        if r["nll_sum"] is not None:
            assert len(q["reference_logprobs"])==len(r["answer_ids"])==r["n_ref"]
            assert math.isclose(-sum(q["reference_logprobs"]),r["nll_sum"])
        else:
            errors.append(q.get("error","absent").split(" {")[0])
    f1 = mean(r["f1"] for r in rows.values())
    n = sum(r["n_ref"] for r in rows.values())
    loss = sum(r["nll_sum"] for r in rows.values())/n if not errors else None
    expected = read(folder/"quality.json")
    assert math.isclose(f1,expected["f1"]) and (loss is None or math.isclose(loss,expected["nll_nats_per_token"]))
    parent = folder.with_name(folder.name.replace("triton-fp8","triton-bf16"))
    df = dn = passed = None
    if parent!=folder:
        base = index(load(parent/"quality-rows.jsonl"))
        assert rows.keys()==base.keys() and all(rows[k][field]==base[k][field] for k in rows
            for field in ("prefix_sha256","doc_id","answers","answer_ids","n_ref"))
        df = f1-mean(r["f1"] for r in base.values())
        if loss is not None:
            dn = loss-sum(r["nll_sum"] for r in base.values())/n
            passed = df>=-1 and dn<=.01
    return dict(run=folder.name,documents=len(rows),natural_stops=sum(x["finish_reason"]=="stop" for x in rows.values()),
                generated_over32=sum(x["completion_tokens"]>32 for x in rows.values()),f1=f1,reference_tokens=n,
                nll_nat_per_token=loss,errors=errors,delta_f1_vs_bf16=df,delta_nll_vs_bf16=dn,within_point_gate=passed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=R/"K1-review-01")
    p.add_argument("--bf16-snapshot",action="store_true",help="Exclude pending Triton FP8 and EP profile imports")
    args = p.parse_args()
    if not __debug__:
        raise SystemExit("Enable validation assertions.")
    paths = [R/(base+suffix) for base in ("A1-graph","A2-graph","A5-native")
             for suffix in ("-raw-01-mixed","-raw-01-burst","-raw-k64-pressure-01","-raw-k128-pressure-01","-raw-k256-pressure-01")]
    archived = sorted(x for x in R.glob("K1-*-raw-*") if x.is_dir() and
                      not (args.bf16_snapshot and x.name.startswith("K1-triton-fp8")))
    if not args.bf16_snapshot:
        archived.extend(sorted(R.glob("K1-triton-*-reconnect-*-kv-long32")))
    paths += [x for x in archived if x.name.endswith(("-mixed","-burst","-kv-long8","-kv-long32","-k64-pressure-01"))]
    events,pairs = [],{}
    windows = [r for x in paths if (x/"engine/score.json").exists() for r in window(x,events,pairs)]
    names = {p.name for p in R.glob("K1-pp2-*-*") if (p/"serve.log").exists() and
             not (args.bf16_snapshot and p.name.startswith("K1-pp2-ta-fp8"))}
    names.update(r["service"] for r in windows)
    names.update(read(R/"K0-attention-context-01/comparison.json")[k]["service"] for k in ("short","long"))
    qa = [quality(x) for x in archived if (x/"quality.json").exists()]
    profiles = ["K0-attention-context-01"]
    if not args.bf16_snapshot:
        profiles.extend(("K1-ta-attention-context-01","K0-A1-attention-context-01","K0-A2-attention-context-01"))
    header = "source cohort condition stage graph logical physical n attention_ms forward_or_ep_scope_ms attention_fraction transport_ms min_context max_context".split()
    profiles = [dict(zip(header,r,strict=True)) for f in profiles if (R/f/"comparison.json").exists() for r in attention(R/f)]
    args.out.mkdir(exist_ok=True,parents=True)
    service_rows = list(services(names))
    if not args.bf16_snapshot:
        assert {f"K1-pp2-ta-{dtype}-{kind}-01" for dtype in ("bf16","fp8") for kind in ("clean","diag")} <= names
    verify_scale_source(service_rows)
    for name,records in (("services",service_rows),("windows",windows),("events",events),("attention",profiles),("quality",qa)):
        with (args.out/(name+".csv")).open("w",encoding="utf8",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        print(name,len(records))


if __name__=="__main__":
    main()
