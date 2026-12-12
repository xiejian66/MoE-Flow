"""Join live PP payloads to same-host CUPTI messages and actual request row maps."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from pair_messages import pair
from summarize_pp import summarize
from trace_pp import kind, launch_modes, load_trace, stage_overlap


def one(folder, pattern):
    files = list(folder.glob(pattern))
    if len(files) != 1:
        raise ValueError(f"expected a single {pattern} in {folder}, found {files}")
    return files[0]


def codec_calls(path, prefix, kernel_kind):
    trace = load_trace(path)
    labels = launch_modes(trace, full_labels=True)
    calls = defaultdict(list)
    for event in trace["traceEvents"]:
        if event.get("cat") == "kernel" and event.get("ph") == "X" and kind(event["name"]) == kernel_kind:
            label = labels.get(event.get("args", {}).get("correlation"), "")
            if label.startswith(prefix):
                ordinal = int(label.split("/")[-1])
                calls[ordinal].append(event["dur"])
    return calls


def verify(engine, tag, out):
    row_dir = engine / "pp-rows"
    sender = one(row_dir, "pp-0-*.jsonl")
    rows = summarize(sender, one(row_dir, "recv-1-*.jsonl"), one(row_dir, "return-1-*.jsonl"))
    by_step = {r["step"]: r for r in (json.loads(line) for line in sender.read_bytes().splitlines())}
    checks = json.loads((engine.parent/tag/"checked-client.json").read_bytes()) if (engine.parent/tag/"checked-client.json").exists() else None
    client_group = None
    if checks:
        prefixes = tuple("chatcmpl-"+rid+"-" for rid in checks["verified_client_ids"])
        picked = [r for r in by_step.values() if r["request_ids"] and all(rid.startswith(prefixes) for rid in r["request_ids"])
                  and checks.get("server_begin_us",0) <= r["monotonic_us"] <= checks.get("server_end_us",float("inf"))]
        seen = {stem for stem in prefixes if any(rid.startswith(stem) for r in picked for rid in r["request_ids"])}
        if seen != set(prefixes):
            raise ValueError("some successful diagnostic clients were absent from the real row trace")
        mixed = [r for r in picked if 0 < sum(n for n,flag in r["row_runs"] if flag) < r["logical_rows"]]
        client_group = dict(input_sha256=checks["input_sha256"], requests=len(seen), steps=len(picked),
                            sender_step_range=[picked[0]["step"], picked[-1]["step"]], mixed_steps=len(mixed),
                            first_mixed_record=mixed[0] if mixed else None,
                            device_packets=sum(r["device_packets"] for r in picked),
                            device_payload_bytes=sum(r["wire_payload_bytes"] for r in picked),
                            effective_modes=Counter(r["used"] for r in picked))
    paths = [one(engine / "trace", f"{tag}*pp{rank}_*rank{rank}.*.pt.trace.json.gz") for rank in (0, 1)]
    messages = pair(paths)
    activity = stage_overlap(paths)
    pack = codec_calls(paths[0], "pp.pack/", "pp_pack")
    unpack = codec_calls(paths[1], "pp.unpack/", "pp_unpack")
    profiled = defaultdict(list)
    recv_call = {}
    for msg in messages["matched_messages"]:
        a = msg["send"]
        if a["op"] == "send" and a["stage"] == 0 and a["scope"] and a["scope"].startswith("pp.send/"):
            step = int(a["scope"].split("/")[-1])
            profiled[step].append(a["payload_bytes"])
            recv_label = msg["recv"].get("scope") or ""
            if recv_label.startswith("pp.recv/"):
                recv_call[step] = int(recv_label.split("/")[-1])
    incomplete = []
    for step, packets in profiled.items():
        actual = by_step[step]
        if len(packets) < actual["device_packets"]:
            incomplete.append(step)
        elif len(packets) != actual["device_packets"] or sum(packets) != actual["wire_payload_bytes"]:
            raise ValueError(f"step {step}: worker device packets and matched NCCL bytes differ")
    complete = [by_step[step] for step in sorted(profiled) if step not in incomplete]
    if not complete:
        raise ValueError("no matched activation sends could be joined to a worker batch")
    device_rows = []
    for rec in complete:
        step = rec["step"]
        prefill = sum(n for n, flag in rec["row_runs"] if flag)
        device_rows.append(dict(step=step, mode=rec["used"], requests=rec["request_ids"],
                                physical_rows=rec["rows"], logical_prefill=prefill,
                                logical_decode=rec["logical_rows"] - prefill,
                                graph_padding=rec["rows"] - rec["logical_rows"],
                                row_runs=rec["row_runs"], paired_forward_packet_bytes=profiled[step],
                                pack_kernel_us=pack[step], unpack_kernel_us=unpack.get(recv_call.get(step), [])))
    both = [r for r in device_rows if r["logical_prefill"] and r["logical_decode"]]
    # A boundary-clipped Kineto interval can contain the message but miss one
    # of the surrounding kernels. Report that partial step separately.
    codec_steps = [r for r in device_rows if r["mode"] != "native"]
    fully_seen = [r for r in codec_steps if r["pack_kernel_us"] and r["unpack_kernel_us"]]
    if codec_steps and not fully_seen:
        raise ValueError("no matched codec step has both CUDA kernels in the paired profile")
    for r in fully_seen:
        blocks = (r["physical_rows"]+4095)//4096
        if (len(r["pack_kernel_us"]) != blocks * (2 if r["mode"] == "C2" else 1)
                or len(r["unpack_kernel_us"]) != blocks):
            raise ValueError(f"unexpected bitmap CUDA launch count at sender step {r['step']}")
    summary = dict(engine=str(engine), tag=tag, validated_wsl_diagnostic=client_group, paired_forward_steps=len(complete),
                   paired_forward_device_messages=sum(len(r["paired_forward_packet_bytes"]) for r in device_rows),
                   paired_logical_mixed_steps=len(both), modes_in_matched_sends=Counter(r["mode"] for r in device_rows),
                   paired_steps_with_both_codec_kernels=len(fully_seen),
                   observed_sender_steps_with_partial_cupti_pairs=incomplete,
                   unmatched_edge_messages=len(messages["unmatched"]), forward_records=device_rows)
    out.mkdir(parents=True, exist_ok=True)
    for key, obj in (("pp-row-summary",rows),("paired-messages",messages),("stage-overlap",activity),("execution-proof",summary)):
        (out/f"{key}.json").write_text(json.dumps(obj, indent=2, ensure_ascii=False)+"\n", encoding="utf8")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("diagnostic_engine", type=Path)
    p.add_argument("trace_tag")
    p.add_argument("output", type=Path)
    args = p.parse_args()
    summary = verify(args.diagnostic_engine, args.trace_tag, args.output)
    print(json.dumps({k: v for k, v in summary.items() if k != "forward_records"}))
