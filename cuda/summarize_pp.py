"""Recalculate mode hits, fallbacks, physical rows and data bytes from a sender trace."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median


def summarize(path, receiver=None, feedback=None):
    shapes = Counter()
    reasons = Counter()
    hits = Counter()
    verified_batch_maps = policy_hits = 0
    packets = payload = native = 0
    metadata_bytes = metadata_packets = metadata_steps = 0
    previous = 0
    warmups=0
    total_parameters = 0
    host = defaultdict(list)
    encoded = []
    mixed = None
    with path.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["step"] != previous + 1:
                raise ValueError(f"missing/repeated sender step after {previous}")
            previous = rec["step"]
            if rec.get("warmup") or (rec.get("request_ids") and all(r.startswith("_warmup_") for r in rec["request_ids"])):
                warmups+=1
                continue
            hits[rec["used"]] += 1
            policy_hits += int(rec.get("policy_hit", False))
            if rec["reason"]:
                reasons[rec["reason"]] += 1
            logical = rec.get("logical_rows")
            if logical is not None and not rec["reason"]:
                if sum(n for n, _ in rec["row_runs"]) != rec["rows"]:
                    raise ValueError(f'invalid row accounting at step {previous}')
                prefill = sum(n for n, flag in rec["row_runs"] if flag)
                compressed = (prefill if rec["used"] == "C1" else
                              rec["rows"] if rec["used"] in ("C2", "C3") else 0)
                expected_bytes = (rec["rows"] * 2048 * 2
                                  + (rec["rows"]-compressed) * 2048 * 2
                                  + compressed * (2048 + 16*2))
                if expected_bytes != rec["wire_payload_bytes"]:
                    raise ValueError(f"wire byte count disagrees with row types at step {previous}")
                if "query_offsets" in rec:
                    offsets = rec["query_offsets"]
                    sizes = rec["scheduled_rows"]
                    if (offsets[0] != 0 or offsets[-1] != logical or len(sizes) != len(rec["request_ids"])
                            or [b-a for a,b in zip(offsets, offsets[1:])] != sizes):
                        raise ValueError(f"inconsistent request boundaries at step {previous}")
                    observed = [flag for n,flag in rec["row_runs"] for _ in range(n)]
                    expected = [done + i < limit for size,done,limit in zip(sizes, rec["prefill_done"], rec["prefill_len"])
                                for i in range(size)] + [False] * (rec["rows"]-logical)
                    if expected != observed:
                        raise ValueError(f"incorrect row phase or padding at step {previous}")
                    verified_batch_maps += 1
                shapes[(rec["rows"], int(logical) - prefill, prefill)] += 1
                if mixed is None and 0<prefill<logical:
                    mixed={k:rec[k] for k in ("step","used","rows","logical_rows","request_ids","scheduled_rows",
                                                "query_offsets","prefill_len","prefill_done","row_runs","wire_payload_bytes") if k in rec}
            if rec["used"]!="native":
                encoded.append((rec["rows"],rec["wire_payload_bytes"]))
            total_parameters+=rec.get("sender_map_parameter_bytes",0)
            for field in ("host_row_classification_us","host_layout_and_wire_alloc_us","host_pack_submit_us",
                          "host_dict_send_submit_us"):
                if rec.get(field) is not None:
                    host[field].append(rec[field])
            packets += rec["device_packets"]
            payload += rec["wire_payload_bytes"]
            if "cpu_metadata_payload_bytes" in rec:
                metadata_bytes += rec["cpu_metadata_payload_bytes"]
                metadata_packets += rec["cpu_metadata_messages"]
                metadata_steps += 1
            # Only compare native BF16 bytes for compatible two-tensor batches.
            native += (rec["wire_payload_bytes"] if rec["used"] == "native"
                       else rec["rows"] * 8192)
    if previous == 0:
        raise ValueError("no sender trace records")
    result=dict(file=str(path), steps=previous-warmups, excluded_warmup_steps=warmups, effective_modes=hits, fallback_or_metadata_reasons=reasons,
                verified_batch_maps=verified_batch_maps, policy_hits=policy_hits,
                cpu_metadata_payload_bytes=metadata_bytes, cpu_metadata_messages=metadata_packets,
                steps_with_metadata_sizes=metadata_steps,
                device_packets=packets, device_payload_bytes=payload, native_device_payload_bytes=native,
                shapes=[dict(physical_rows=key[0], logical_decode=key[1], logical_prefill=key[2], steps=n)
                        for key, n in sorted(shapes.items())])
    def describe(timings):
        return {key:dict(n=len(values),median_us=median(values),max_us=max(values)) for key,values in timings.items()}

    result.update(first_mixed_step=mixed,sender_map_parameter_bytes=total_parameters,sender_host=describe(host))
    totals=Counter()
    for (physical,decode,prefill),frequency in shapes.items():
        padding=physical-decode-prefill
        totals.update(physical=physical*frequency,prefill=prefill*frequency,decode=decode*frequency,
                      padding=padding*frequency,steps_with_padding=frequency*int(padding>0))
    full=totals["physical"]*8192
    result["verified_row_totals"]=dict(totals)
    result["projected_bytes_on_verified_row_order"]=dict(native=full,C0=full,C1=full-2016*totals["prefill"],
                                                         C2=6176*totals["physical"],C3=6176*totals["physical"],
                                                         additional_C3_savings_from_live_decode=2016*totals["decode"],
                                                         additional_C3_savings_from_padding=2016*totals["padding"])
    if receiver:
        consumed=[]
        recv_host=defaultdict(list)
        parameter_bytes=0
        last=0
        with receiver.open(encoding="utf8") as f:
            for line in f:
                rec=json.loads(line)
                if rec["receiver_call"]<=last:
                    raise ValueError("duplicate or unordered unpack callback")
                last=rec["receiver_call"]
                consumed.append((rec["rows"],rec["wire_payload_bytes"]))
                parameter_bytes+=rec.get("receiver_map_parameter_bytes",0)
                for k in ("host_dict_recv_submit_us","host_layout_and_alloc_us","host_unpack_submit_us"):
                    recv_host[k].append(rec[k])
        if consumed!=encoded:
            raise ValueError(f"receiver packet sequence differs from sender: {len(consumed)} vs {len(encoded)}")
        result["receiver"]=dict(file=str(receiver),matched_encoded_steps=len(consumed),
                                map_parameter_bytes=parameter_bytes,host=describe(recv_host))
    if feedback:
        counts=Counter()
        submit=[]
        with feedback.open(encoding="utf8") as f:
            for line in f:
                rec=json.loads(line)
                counts["steps"]+=1
                counts["skipped_steps"]+=int(rec["device_packets"]==0)
                for k in ("device_packets","sample_bytes","combined_count_bytes"):
                    counts[k]+=rec[k]
                submit.append(rec["host_submit_us"])
        result["sample_feedback"]=dict(file=str(feedback),**counts,
                                       median_host_submit_us=median(submit) if submit else None)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sender_trace", type=Path)
    parser.add_argument("--receiver",type=Path,help="encoded-packet callbacks from the same run")
    parser.add_argument("--feedback",type=Path,help="last stage's sampled-token broadcast log")
    args=parser.parse_args()
    print(json.dumps(summarize(args.sender_trace,args.receiver,args.feedback), indent=2))
