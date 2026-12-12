"""Read-only CPU audit of the archived PP experiments. Run at the project root."""
import argparse
import csv
import hashlib
import json
import math
import re
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ("eval", "cuda")]
from score import index, load, rows_from, score
from summarize_pp import summarize
from trace_pp import load_trace, union_us
from verify_service import verify

R = Path("runs")
MODES = ("native", "C0", "C1", "C2", "C3", "C4")
POLICY = R / "C4-frozen-wire-01/policy.json"
CHECK = R / "C3-pp2-diag-01-wire-check/check.json"
A5 = R / "A5-pp2-diag-02"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hardware():
    intake = (R / "HW0-intake/instance.txt").read_text(encoding="utf8")
    p2p = Counter(re.findall(r"\b(?:GNS|TNS|OK)\b", intake.split("Legend:")[1]))
    assert sum(p2p.values()) == 56 and not p2p["OK"]
    links = defaultdict(list)
    for sample in rows_from(R / "G1-A0/physical-gpus.jsonl"):
        for g in sample["gpus"]:
            assert g["uuid"] in intake
            if float(g["utilization.gpu"]) > 0:
                links[g["index"]].append((int(g["pcie.link.gen.current"]), int(g["pcie.link.width.current"])))
    assert len(links) == 8
    old = Path("moe-ep-topology-study/straggler/isolation.log")
    fixed = {}
    for line in old.read_text(encoding="utf8").splitlines():
        if line.startswith("ISOLATION "):
            x = json.loads(line.split(" ", 1)[1])
            if x["all_tokens"] == 224 and x["layout"].startswith("ep7_"):
                assert x["rows_per_rank"] * len(x["members"]) == 224
                fixed[x["layout"]] = median(x["samples_ms"])
    assert len(fixed) == 2
    result = {}
    for layout in ("A1", "A2"):
        base = R / (layout + "-graph-kernel-timeline")
        with (base / "common-interval.csv").open(encoding="utf8") as f:
            common = list(csv.DictReader(f))
        lo, hi = (int(common[0][k]) for k in ("start_ns", "end_ns"))
        comm = defaultdict(list)
        with (base / "kernels.csv").open(encoding="utf8") as f:
            for row in csv.DictReader(f):
                if row["type"] == "collective / transport":
                    a, b = max(lo, int(row["start_ns"])), min(hi, int(row["end_ns"]))
                    if b > a:
                        comm[row["trace index"]].append((a, b))
        ratios = []
        for row in common:
            ns = union_us(comm[row["trace index"]])
            assert abs(ns / 1e6 - float(row["transport_only_ms"]) - float(row["transport_with_other_kernel_ms"])) < 1e-5
            ratios.append(ns / (hi - lo))
        result[layout] = dict(common_ms=(hi-lo)/1e6, transport_residency_fraction_by_trace=ratios,
                              mean_transport_fraction=mean(ratios))
    return dict(read_p2p=p2p, max_gen_width_active={k:max(v) for k,v in links.items()},
                historical_224_token_ms=fixed, service_smoke=result)


def controls():
    synthetic = {}
    for path in ("bench.log","repeat.log"):
        raw = Path("moe-ep-topology-study/high-concurrency") / path
        points = {}
        for line in raw.read_text(encoding="utf8").splitlines():
            if line.startswith("CUDA_BOUNDARY "):
                rec = json.loads(line.split(" ",1)[1])
                if rec["rows"] == rec["decode_rows"] and rec["rows"] in (1,64,128):
                    points[rec["rows"]] = {key:median(values) for key,values in rec["windows_ms"].items()}
        assert set(points) == {1,64,128}
        synthetic[path] = points
    probes = {}
    for folder in ("CUDA-sm89-link-0001","CUDA-local-bitmap-0002"):
        checks = load(R / folder / "check.jsonl")
        device = checks.pop()
        assert {(r["probe"],r["mode"]) for r in checks} == {(i,m) for m in MODES[1:5] for i in range(5)}
        assert all(r["bitwise_reference"] and r["graph_replay"]==bool(r["rows"]) for r in checks)
        probes[folder] = dict(device=device, checks=len(checks), graphs=sum(r["graph_replay"] for r in checks))
    cross = load(R/"CUDA-local-bitmap-0002/cross.jsonl")
    assert len(cross)==32 and all(x["exact_vs_legacy"] for x in cross)
    seq = read(R/"CUDA-sm89-bitmap-idle-0001/sequence.json")["verified_receives_per_mode"]
    assert seq == {mode:10 for mode in MODES[:5]}
    totals = summarize(next((A5/"pp-rows").glob("pp-0-*.jsonl")))
    return dict(historical_synthetic_decode_medians_ms=synthetic, probes=probes, local_cross_checks=len(cross),
                sm89_idle_receives_before_profiler_exit_failure=seq, native_a5_diag_steps=totals["steps"],
                native_a5_rows=totals["verified_row_totals"],
                projected_same_row_order_bytes=totals["projected_bytes_on_verified_row_order"])


def f32(bits):
    return (bits.astype("<u4") << 16).view("<f4")


def bf16(x):
    bits = np.asarray(x, dtype="<f4").view("<u4")
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype("<u2")


def packets():
    """Compute packet SHA256 independently. Read only the two raw BF16 storages."""
    sender = {r["step"]:r for r in rows_from(next((A5/"pp-rows").glob("pp-0-*.jsonl")))}
    results = {}
    for sample in read(CHECK)["samples"]:
        path = R / sample["sample"]
        assert sha(path) == sample["sample_sha256"]
        record = sender[int(path.name.split("-")[1])]
        flags = [flag for n,flag in record["row_runs"] for _ in range(n)]
        n = len(flags)
        logical = record["logical_rows"]
        assert (n,logical) == (sample["rows"],sample["logical_rows"])
        with zipfile.ZipFile(path) as z:
            assert z.read("archive/byteorder") == b"little"
            h, r = (np.frombuffer(z.read(f"archive/data/{i}"), "<u2").reshape(n,2048) for i in (0,1))
        x = f32(h).reshape(n,16,128)
        assert np.isfinite(x).all()
        scale = bf16(np.abs(x).max(axis=2) / np.float32(127))
        scale[scale == 0] = 0x3f80
        s = f32(scale)[:,:,None]
        q = np.rint(np.clip(x / s, -127, 127)).astype("i1")
        diff = f32(bf16(q * s)).astype("f8") - x
        error = {}
        for phase,flag in (("decode",False),("prefill",True)):
            ids = [i for i in range(logical) if flags[i] == flag]
            if ids:
                d = diff[ids]
                error[phase] = dict(rows=len(ids), rmse=float(np.sqrt(np.mean(d*d))),
                                    max_abs=float(np.abs(d).max()), changed_fraction=float(np.mean(d != 0)))
        sizes = {}
        for mode,observed in sample["modes"].items():
            wire = bytearray()
            for i in range(n):
                wire.extend(r[i].tobytes())
                if mode in ("C2","C3") or (mode == "C1" and flags[i]):
                    wire.extend(q[i].tobytes() + scale[i].tobytes())
                else:
                    wire.extend(h[i].tobytes())
            assert len(wire) == observed["bytes"]
            assert hashlib.sha256(wire).hexdigest() == observed["packet_sha256"]
            assert observed["reference_checked_rows"] == observed["residual_bitwise_rows"] == n
            sizes[mode] = len(wire)
        assert set(sizes) == set(MODES[1:5]) and sample["C2_C3_bitwise_identical"]
        results[path.name] = dict(verified_packet_sizes=sizes, padding=n-logical, quantization_error=error)
    return results


def windows(policy, samples):
    rows = []
    for source in policy["sources"]:
        path = Path(source["source"])
        assert sha(path) == source["sha256"]
        data = read(path)
        sample = Path(data["sample"]).name
        assert data["sample_sha256"] == sha(A5 / "pp-samples" / sample)
        sizes = dict(native=8192*data["rows"], **samples[sample]["verified_packet_sizes"])
        w = data["windows_ms"]
        for child,parent in (("C0","native"),("C1","C0"),("C2","C0"),("C3","C2"),("C3","C1")):
            delta = [(a-b)*1000 for a,b in zip(w[child],w[parent],strict=True)]
            assert len(delta) == data["rounds"] == 5 and data["steps"] == 12
            rows.append(dict(source=path.as_posix(), sample=sample, child=child, parent=parent,
                             child_bytes=sizes[child], parent_bytes=sizes[parent],
                             median_paired_us=round(median(delta),4), faster_windows=sum(x<0 for x in delta),
                             window_deltas_us=[round(x,4) for x in delta]))
    return rows


def trace(tmp, policy):
    result = {}
    for mode in MODES:
        if mode == "native":
            engine, tag = R / "A5-pp2-diag-03", "A5-PP2-concurrent12-trace-03"
        else:
            engine, tag = R / f"{mode}-pp2-diag-01", f"{mode}-PP2-concurrent12-trace-01"
            for service in (engine, R / f"{mode}-pp2-clean-01"):
                manifest = (service/"manifest.sha256").read_text(encoding="utf8")
                assert any(line.endswith("/libboundary_rows.so") and line.startswith(read(CHECK)["library_sha256"])
                           for line in manifest.splitlines())
                env = (service/"launch.env").read_text(encoding="utf8").splitlines()
                assert f"MOE_PP_MODE={mode}" in env and "effective_pp_backend=bitmap" in env
        proof = verify(engine,tag,tmp)
        stats = read(tmp/"pp-row-summary.json")
        symbols = set()
        for path in (engine/"trace").glob(tag+"*.json.gz"):
            for ev in load_trace(path)["traceEvents"]:
                if ev.get("cat")=="kernel" and "bitmap_" in ev["name"]:
                    symbols.add(ev["name"].split("::")[-1].split("(")[0])
        if mode != "native":
            assert proof["forward_records"] == read(R/f"{mode}-PP-evidence-01/execution-proof.json")["forward_records"]
            names = ({"bitmap_pack_kernel<false, true>","bitmap_pack_kernel<true, false>"} if mode=="C2"
                     else {"bitmap_pack_kernel<true, true>"})
            assert symbols == names | {"bitmap_unpack_kernel"}
        else:
            assert not symbols
        groups = defaultdict(list)
        messages = defaultdict(list)
        for msg in read(tmp/"paired-messages.json")["matched_messages"]:
            scope = msg["send"]["scope"] or ""
            if scope.startswith("pp.send/"):
                messages[int(scope.split("/")[-1])].append(msg)
        for rec in proof["forward_records"]:
            group = (rec["mode"],rec["logical_prefill"],rec["logical_decode"],rec["graph_padding"])
            groups[group].append(rec)
        summary = []
        for (used,p,d,pad), rows in sorted(groups.items()):
            hits = [x for x in rows if x["pack_kernel_us"] and x["unpack_kernel_us"]]
            summary.append(dict(used=used,prefill=p,decode=d,padding=pad,matched_steps=len(rows),
                                first_step=rows[0]["step"], packets_bytes=rows[0]["paired_forward_packet_bytes"],
                                full_codec_steps=len(hits),pack_launches=sum(len(x["pack_kernel_us"]) for x in hits),
                                unpack_launches=sum(len(x["unpack_kernel_us"]) for x in hits),
                                median_pack_sum_us=median(sum(x["pack_kernel_us"]) for x in hits) if hits else None,
                                median_unpack_sum_us=median(sum(x["unpack_kernel_us"]) for x in hits) if hits else None,
                                **{f"median_{side}_residency_sum_us":median(
                                    sum(m[side]["kernel_us"] for m in messages[x["step"]]) for x in rows)
                                   for side in ("send","recv")}))
        stats["sample_feedback"]["file"] = Path(stats["sample_feedback"]["file"]).as_posix()
        result[mode] = dict(engine=engine.name, tag=tag, steps=stats["steps"], uses=stats["effective_modes"],
                            kernel_symbols=sorted(symbols), device_bytes=stats["device_payload_bytes"],
                            metadata_bytes=stats["cpu_metadata_payload_bytes"], packets=stats["device_packets"],
                            fallbacks=stats["fallback_or_metadata_reasons"], return_path=stats["sample_feedback"],
                            paired_forward_steps=proof["paired_forward_steps"],
                            paired_codec_steps=proof["paired_steps_with_both_codec_kernels"], shapes=summary)
    decisions = Counter()
    lossy = []
    for r in rows_from(next((R/"C4-pp2-diag-01/pp-rows").glob("pp-0-*.jsonl"))):
        if r["warmup"]:
            continue
        key = ",".join(f"{n}{'p' if f else 'r'}" for n,f in r["row_runs"])
        hit = key in policy["choices"]
        assert r["policy_key"] == key and r["policy_hit"] == hit and not r["reason"]
        assert r["used"] == policy["choices"].get(key,policy["default"])
        if r["used"]=="C2":
            lossy.append(dict(step=r["step"], requests=r["request_ids"], key=key))
        decisions[key, r["used"], hit, r["rows"]-r["logical_rows"]] += 1
    result["C4"]["C2_sender_records"] = lossy
    result["C4"]["lookup"] = [dict(key=k, used=u, hit=h, padding=p, steps=count)
                               for (k,u,h,p),count in sorted(decisions.items())]
    return result


def replay(run, tmp):
    base = R / run
    e = base / "engine"
    captured = read(e / "score.json")
    client = base / "replay" if (base / "replay").exists() else base
    meta = read(client / "client-meta.json")
    assert "WSL" in meta["platform"] and meta["manifest_sha256"] == captured["manifest_sha256"]
    plan = Path(meta["command"][1])
    args = SimpleNamespace(manifest=plan,run=client,tokens=e/"tokens.jsonl",queue=None,
                           start_s=captured["window_start_s"],duration_s=captured["window_duration_s"],
                           server_start_us=captured["server_start_us"],server_stop_us=captured["server_stop_us"],
                           lag_limit_ms=captured["lag_limit_ms"],details=tmp/"requests.jsonl")
    recomputed = score(args)
    fields = ("planned","success","passes","send_valid","p95_ttft_us","p95_of_request_chunk_p95_us",
              "p95_of_request_itl_p95_us","failure_reasons")
    assert all(captured[k] == recomputed[k] for k in fields), run
    measured = index(load(args.details))
    assert measured == index(load(e/"per-request.jsonl")), run
    routes = {k:v["replica"] for k,v in index(load(e/"routes.jsonl")).items()}
    tokens = {k:v["token_ids"] for k,v in index(load(args.tokens)).items()}
    roles = {}
    for role in ("main","aux","unrouted"):
        requests = [r for k,r in measured.items() if routes.get(k,"unrouted") == role]
        roles[role] = dict(requests=len(requests), passes=sum(r["passes"] for r in requests))
    steps = Counter()
    for s in rows_from(e/"steps.jsonl"):
        if s["replica"] == "pp2" and args.server_start_us <= s["server_us"] < args.server_stop_us:
            steps[s["prefill_rows"], s["decode_rows"]] += 1
    pure = {d:n for (p,d),n in sorted(steps.items()) if p == 0 and d > 0}
    summary = dict(run=run, manifest_sha256=sha(plan), server_window_mapping=captured["mapping"],
                   by_role=roles, pp2_scheduled_steps=sum(steps.values()), pure_decode_steps=sum(pure.values()),
                   pure_decode_by_logical_rows=pure, no_prefill_decode_row_sum=sum(d*n for d,n in pure.items()),
                   total_scheduled_decode_rows=sum(d*n for (_,d),n in steps.items()),
                   **{k:recomputed[k] for k in fields})
    return summary,measured,routes,tokens


def e2e(tmp):
    modes = {k:("S1-static" if k=="native" else k+"-fixed") for k in MODES}
    workloads = {
        "mixed": {**{k:v+"-raw-01-mixed" for k,v in modes.items()},
                  "C1-reconnect":"C1-fixed-reconnect-01-mixed","A5":"A5-native-raw-01-mixed"},
        "pressure": {**{k:v+"-raw-k64-pressure-01" for k,v in modes.items()},
                     "A5":"A5-native-raw-k64-pressure-01"},
        "validation": {k:f"{k}-fixed-validation-01-validation-mixed" for k in ("C0","C4")},
        "burst": {k:f"{k}-fixed-validation-01-burst" for k in ("C0","C4")},
        "extended": {"A5":"A5-native-clean-capacity-r2p5-02", "C0":"C0-fixed-clean-capacity-r2p5-01",
                     "C3":"C3-fixed-clean-capacity-r2p5-01"}}
    pairs = (("C0","native"),("C0","A5"),("C1","C0"),("C1-reconnect","C0"),("C2","C0"),
             ("C3","C2"),("C3","C1"),("C3","C1-reconnect"),("C4","C0"),("C3","C0"))
    result = {}
    for label, group in workloads.items():
        runs = {k:replay(v,tmp) for k,v in group.items()}
        assert len({v[0]["manifest_sha256"] for v in runs.values()}) == 1
        comparisons = {}
        for child, parent in pairs:
            if child not in runs or parent not in runs:
                continue
            _, a, ar, at = runs[child]
            _, b, br, bt = runs[parent]
            assert a.keys() == b.keys()
            shared = {k for k in a if k in ar and k in br and ar[k]==br[k] and k in at and k in bt}
            info = dict(all_routes_identical=ar==br, measured=len(a), aligned=len(shared),
                        unaligned=len(a)-len(shared))
            for role in ("main","aux"):
                ids = [k for k in shared if ar[k]==role]
                info[role] = dict(measured_with_both_tokens=len(ids), identical=sum(at[k]==bt[k] for k in ids),
                                  gained=sum(a[k]["passes"] and not b[k]["passes"] for k in ids),
                                  lost=sum(b[k]["passes"] and not a[k]["passes"] for k in ids))
            comparisons[child+" vs "+parent] = info
        result[label] = dict(runs={k:v[0] for k,v in runs.items()}, comparisons=comparisons)
    return result


def qa(run):
    base = R/run
    route = read(base/"aux-routes.json")
    assert route["matched"] and route["expected_name"]=="aux"
    client = index(load(base/"client.jsonl"))
    scores = index(load(base/"quality-rows.jsonl"))
    ll = index(load(base/"nll.jsonl"))
    assert scores.keys() == ll.keys() == client.keys()
    assert len({r["doc_id"] for r in scores.values()}) == len(scores)
    actual = []
    for rid, r in scores.items():
        l = ll[rid]
        assert r["status"] == client[rid]["status"] == "success"
        assert r["prediction"] == "".join(c["text"] for c in client[rid]["chunks"])
        assert r["answer_ids"]==l["answer_ids"] and r["prefix_sha256"]==l["prefix_sha256"]
        assert len(l["reference_logprobs"])==r["n_ref"]==len(l["answer_ids"])
        assert math.isclose(-sum(l["reference_logprobs"]), r["nll_sum"])
        actual.extend(l["reference_logprobs"])
    f1 = mean(r["f1"] for r in scores.values())
    nll = -sum(actual) / len(actual)
    q = read(base/"quality.json")
    assert math.isclose(f1,q["f1"]) and math.isclose(nll,q["nll_nats_per_token"])
    return dict(run=run,documents=len(scores),reference_tokens=len(actual),f1=f1,nll=nll,
                generation_termination=Counter(x["finish_reason"] for x in scores.values()),
                generated_over_32=sum(x["completion_tokens"]>32 for x in scores.values())),scores


def quality():
    result = {}
    for suite in ("aux","aux-long","validation"):
        if suite=="validation":
            paths = {"native":"S1-static-raw-01-validation-quality-aux",
                     **{k:k+"-fixed-validation-01-validation-quality-aux" for k in ("C0","C4")}}
        else:
            paths = {k:("S1-static" if k=="native" else k+"-fixed")+"-raw-01-quality-"+suite for k in MODES[:5]}
        runs = {k:qa(v) for k,v in paths.items()}
        pairs = {}
        for child in paths:
            for parent in ("native","C0","C1","C2"):
                if parent not in paths or MODES.index(parent)>=MODES.index(child):
                    continue
                a, ar = runs[child]
                b, br = runs[parent]
                assert ar.keys()==br.keys()
                assert all(ar[r][f]==br[r][f] for r in ar for f in ("doc_id","prefix_sha256","answer_ids"))
                f, n = a["f1"]-b["f1"], a["nll"]-b["nll"]
                losses = {k:v["f1"]-br[k]["f1"] for k,v in ar.items()}
                worst = min(losses,key=losses.get)
                pairs[child+" vs "+parent] = dict(delta_f1=f,delta_nll=n,passes_point_gate=f>=-1 and n<=.01,
                    matching_predictions=sum(ar[k]["prediction"]==br[k]["prediction"] for k in ar),
                    worst_request_id=worst,worst_delta_f1=losses[worst])
        result[suite] = dict(runs={k:v[0] for k,v in runs.items()},comparisons=pairs)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=R/"CUDA-review-01")
    out = parser.parse_args().out
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    assert sha(POLICY) == "893920e1e407215adec90f3393709cb953b5dc54d183fd0281ba2a518ca6df50"
    policy = read(POLICY)
    results = {"quality":quality(), "packet-check":packets(), "hardware":hardware(), "controls":controls()}
    results["paired-windows"] = windows(policy, results["packet-check"])
    with tempfile.TemporaryDirectory() as temp:
        results["e2e"] = e2e(Path(temp))
        results["trace"] = trace(Path(temp),policy)
    out.mkdir(parents=True,exist_ok=True)
    for name, data in results.items():
        (out/(name+".json")).write_bytes((json.dumps(data, indent=2,ensure_ascii=False)+"\n").encode("utf8"))
    print(f"Verified {len(results['packet-check'])} activation samples, {len(results['trace'])} traces, "
          f"{sum(len(q['runs']) for q in results['e2e'].values())} E2E runs. Wrote {out}.")


if __name__=="__main__":
    main()
