"""Read existing development tunnel socket counters on WSL. No traffic or payload capture."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
SERVICE="moe-h24-stream-20261211.service"


def paths(pid):
    found={pid}
    for _ in range(3):
        for parent in list(found):
            try:
                s=Path(f"/proc/{parent}/task/{parent}/children").read_text()
                found.update(int(i) for i in s.split())
            except (FileNotFoundError,ProcessLookupError):
                continue
    return found


def counters(line):
    pairs=dict(q.split(":",1) for q in line.split() if ":" in q)
    result={k:int(pairs[k]) for k in ("bytes_sent","bytes_acked","bytes_received","bytes_retrans",
                                     "lastrcv","lastack","lastsnd","notsent") if k in pairs}
    if "retrans" in pairs:
        result["total_retrans"]=int(pairs["retrans"].split("/")[-1])
    if "rtt" in pairs:
        result["tcp_ack_rtt_ms"]=float(pairs["rtt"].split("/")[0])
    return result


def project_legs(lines, owners, local, windows):
    sockets=[]
    for i,line in enumerate(lines):
        if line.startswith((" ","\t")) or len(line.split())<5:
            continue
        state,recv,send,src,dst=line.split()[:5]
        processes={int(s) for s in re.findall(r"pid=(\d+)",line)}
        stats=dict(state=state,recv_q=int(recv),send_q=int(send))
        if i+1<len(lines) and lines[i+1].startswith((" ","\t")):
            stats.update(counters(lines[i+1]))
        sockets.append((src,dst,processes,stats))
    for src,dst,ids,s in sockets:
        if not ids.intersection(owners) or not dst.endswith(f":{local}"):
            continue
        summary={"loopback":s}
        for dest,origin,processes,back in sockets:
            if (dest,origin)!=(dst,src):
                continue
            summary["relay"]=back
            for _,remote,workers,w in sockets:
                if workers.intersection(processes) and remote.endswith(f":{windows}"):
                    summary["windows"]=w
        return summary
    return {}


def sample(local,windows):
    values=subprocess.check_output(["systemctl","--user","show",SERVICE,
        "-p","MainPID,NRestarts"],text=True,timeout=3)
    fields={k:int(v) for k,v in (x.split("=",1) for x in values.splitlines())}
    pid=fields.get("MainPID",0)
    if pid:
        query=f"( sport = :{local} or dport = :{local} or dport = :{windows} )"
        lines=subprocess.check_output(["ss","-Htinp",query],text=True,timeout=3).splitlines()
        fields.update(project_legs(lines,paths(pid),local,windows))
    timing=ROOT/"runs/.timing-active"
    try:
        fields["run"]=Path(timing.read_text().strip()).name
    except FileNotFoundError:
        fields["run"]=None
    return fields


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--seconds",type=int,default=3600)
    cli.add_argument("--every",type=float,default=4)
    cli.add_argument("--wsl-port",type=int,default=17893)
    cli.add_argument("--windows-port",type=int,default=7897)
    a=cli.parse_args()
    deadline=time.monotonic()+a.seconds
    a.output.parent.mkdir(exist_ok=True,parents=True)
    count=0
    with a.output.open("x",encoding="utf8") as f:
        while time.monotonic()<deadline and not (ROOT/"runs/frozen-01/selection.json").exists():
            now=time.time_ns()//1000
            try:
                metrics=sample(a.wsl_port,a.windows_port)
            except (ValueError,OSError,subprocess.SubprocessError) as e:
                metrics={"error":type(e).__name__}
            print(json.dumps(dict(wall_us=now,**metrics),separators=(",",":")),file=f,flush=True)
            count+=1
            time.sleep(max(0,min(a.every,deadline-time.monotonic())))
    print(count,"observations")


if __name__=="__main__":
    main()
