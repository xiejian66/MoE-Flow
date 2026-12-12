"""Match individual NCCL P2P sends and receives across two same-host PP profiles."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from trace_pp import launch_modes, load_trace


WIDTH = {"Char":1,"Byte":1,"UInt8":1,"Int8":1,"Bool":1,"BFloat16":2,"Half":2,"Short":2,
         "Float":4,"Int":4,"Int32":4,"Long":8,"Int64":8,"Double":8}


def pair(paths):
    profiles=[load_trace(path) for path in paths]
    hosts=[profile.get("host_name") for profile in profiles]
    if not hosts[0] or hosts[0]!=hosts[1]:
        raise ValueError("PP stages must have simultaneous traces from the same host")
    base=min(profile["baseTimeNanoseconds"] for profile in profiles)
    messages=defaultdict(lambda:defaultdict(list))
    unpack=defaultdict(list)
    skipped=0
    for stage,profile in enumerate(profiles):
        labels=launch_modes(profile,full_labels=True)
        offset=(profile["baseTimeNanoseconds"]-base)/1000
        for event in profile["traceEvents"]:
            if event.get("cat")!="kernel" or event.get("ph")!="X":
                continue
            info=event.get("args",{})
            scope=labels.get(info.get("correlation"))
            begin=event["ts"]+offset
            end=begin+event["dur"]
            if scope and scope.startswith("pp.unpack/") and "unpack_kernel(" in event["name"]:
                unpack[stage,scope.split("/")[-1]].append([begin,end])
            op=info.get("Collective name","").lower()
            direction=op
            if op=="broadcast" and info.get("Process Group Description")=="pp_broadcast":
                # PPHandler creates a dedicated group; the last PP stage sends.
                direction="send" if stage==1 else "recv"
            if direction not in ("send","recv"):
                continue
            if any(k not in info for k in ("Comms Id","Seq","Process Group Name")):
                skipped+=1
                continue
            key=(info["Process Group Name"],info["Seq"],info["Comms Id"])
            n=info.get("In msg nelems")
            dtype=info.get("dtype")
            payload=n*WIDTH[dtype] if n is not None and dtype in WIDTH else None
            messages[key][direction].append(dict(stage=stage,op=op,stream=info.get("stream"),scope=scope,
                                                  begin_us=begin,end_us=end,kernel_us=event["dur"],
                                                  nelems=n,dtype=dtype,payload_bytes=payload))
    matched=[]
    unmatched=[]
    for (group,seq,comm),ends in messages.items():
        send,recv=ends["send"],ends["recv"]
        row=dict(process_group=group,seq=seq,comms_id=comm)
        if len(send)!=1 or len(recv)!=1:
            unmatched.append(dict(**row,sends=send,receives=recv))
            continue
        a,b=send[0],recv[0]
        if a["stage"]==b["stage"] or (a["nelems"],a["dtype"])!=(b["nelems"],b["dtype"]):
            raise ValueError(f"inconsistent sender/receiver for NCCL message {comm}")
        row.update(send=a,recv=b,start_skew_recv_minus_send_us=b["begin_us"]-a["begin_us"],
                   simultaneous_kernel_residency_us=max(0,min(a["end_us"],b["end_us"])-max(a["begin_us"],b["begin_us"])))
        if b["scope"] and b["scope"].startswith("pp.recv/"):
            matches=unpack[b["stage"],b["scope"].split("/")[-1]]
            if matches:
                row["recv_kernel_end_to_unpack_start_us"]=min(x[0] for x in matches)-b["end_us"]
        matched.append(row)
    matched.sort(key=lambda row:row["send"]["begin_us"])
    return dict(host=hosts[0],base_time_ns=base,matched_messages=matched,unmatched=unmatched,
                p2p_kernels_without_ids=skipped,inputs=[p.as_posix() for p in paths],
                interval_scope="CUPTI device kernel residency; signed skew compares kernel start on the two ranks")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage0",type=Path)
    cli.add_argument("stage1",type=Path)
    args=cli.parse_args()
    if args.stage0.resolve()==args.stage1.resolve():
        cli.error("requires two distinct rank traces")
    print(json.dumps(pair([args.stage0,args.stage1]),indent=2))
