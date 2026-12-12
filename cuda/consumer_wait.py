"""Reconstruct one receive-to-consumer dependency from a paired PP2 trace."""
import argparse
import json
from pathlib import Path

from trace_pp import launch_modes, load_trace


def reconstruct(engine, evidence, tag, step):
    proof=json.loads((evidence/"execution-proof.json").read_bytes())
    row=next(r for r in proof["forward_records"] if r["step"]==step)
    msgs=json.loads((evidence/"paired-messages.json").read_bytes())
    msg=next(m for m in msgs["matched_messages"] if (m["send"].get("scope") or "").endswith(f"/{step}")
             and m["send"]["stage"]==0 and m["send"].get("op")=="send")
    rec=msg["recv"]
    ordinal=int(rec["scope"].split("/")[-1])
    path=next((engine/"trace").glob(f"{tag}*pp1_*rank1.*.gz"))
    trace=load_trace(path)
    labels=launch_modes(trace,full_labels=True)
    shift=(trace["baseTimeNanoseconds"]-msgs["base_time_ns"])/1000
    events=trace["traceEvents"]
    unpack=next(e for e in events if e.get("cat")=="kernel" and
                labels.get(e.get("args",{}).get("correlation"),"").endswith(f"/{ordinal}")
                and "bitmap_unpack_kernel(" in e["name"])
    args=unpack["args"]
    issued=next(e for e in events if e.get("cat") in ("cuda_runtime","cuda_driver") and
                e.get("args",{}).get("correlation")==args["correlation"])
    gpu=[e for e in events if e.get("cat") in ("kernel","gpu_memcpy","gpu_memset") and e["args"].get("stream")==args["stream"]]
    prior=max((e for e in gpu if e["ts"]<unpack["ts"]),key=lambda e:e["ts"]+e["dur"])
    next_ops=sorted((e for e in gpu if e["ts"]>unpack["ts"]),key=lambda e:e["ts"])[:3]
    end=rec["end_us"]
    def related(e):
        return dict(symbol=e["name"],start_relative_recv_end_us=e["ts"]+shift-end,
                    end_relative_recv_end_us=e["ts"]+e["dur"]+shift-end)
    return dict(source_trace=path.as_posix(),send_step=step,receiver_call=ordinal,forward=row,paired_nccl=msg,
                consumer_stream=args["stream"],host_unpack_enqueue=related(issued),prior_consumer_stream_activity=related(prior),
                unpack=related(unpack),following_consumer_ops=[related(e) for e in next_ops],
                enqueue_correlation=args["correlation"],local_compute_stream_gap_us=unpack["ts"]-(prior["ts"]+prior["dur"]),
                scope="Observed dependency in one step. NCCL receive residency includes peer waiting; it is not link transmission time.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("engine",type=Path)
    p.add_argument("evidence",type=Path)
    p.add_argument("tag")
    p.add_argument("step",type=int)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(reconstruct(a.engine,a.evidence,a.tag,a.step),indent=2)+"\n",encoding="utf8")
