"""Switch only an idle, owned PP2 auxiliary server; preserve its core launch settings."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import time
import urllib.error
import urllib.request


BASE=Path("/workspace/moe/high-concurrency-20261211")
CORE=("MOE_EAGER","MOE_MAX_LEN","MOE_BATCH","MOE_SEQS","MOE_GPU_MEM","MOE_PP_LAYERS",
      "MOE_PP_CARDS","MOE_SCHEDULER_CLS","MOE_S2_COSTS","MOE_CAPTURE_ROUTES")


def get(port,path):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/{path}",timeout=3) as r:
        return r.read()


def listening(port):
    try:
        return bool(get(port,"v1/models"))
    except (OSError,urllib.error.URLError):
        return False


def baseline_env(run,model):
    command=(run/"command.txt").read_text()
    argv=shlex.split(command)
    if (argv[argv.index("serve")+1]!=model or argv[argv.index("--pipeline-parallel-size")+1]!="2" or
            argv[argv.index("--port")+1]!="18102"):
        raise ValueError("baseline must be an auxiliary PP2 for the same checkpoint")
    settings=dict(line.split("=",1) for line in (run/"launch.env").read_text().splitlines() if "=" in line)
    if settings.get("physical_cards")!="2,1":
        raise ValueError("different baseline PP device ordering")
    env={k:settings[k] for k in CORE if k in settings}
    for key,opt in (("MOE_MAX_LEN","--max-model-len"),("MOE_BATCH","--max-num-batched-tokens"),
                    ("MOE_SEQS","--max-num-seqs"),("MOE_GPU_MEM","--gpu-memory-utilization"),
                    ("MOE_SCHEDULER_CLS","--scheduler-cls")):
        if opt in argv:
            env[key]=argv[argv.index(opt)+1]
    env["MOE_EAGER"]=str(int("--enforce-eager" in argv))
    env["MOE_CAPTURE_ROUTES"]=str(int("--enable-return-routed-experts" in argv))
    env["MOE_PP_BASE_PROFILE"]=str(int("--profiler-config" in argv))
    return env,hashlib.sha256(command.encode()).hexdigest()


def switch(args):
    name=re.compile(r"[A-Za-z0-9_-]+")
    if any(not name.fullmatch(run) for run in (args.current,args.new)):
        raise ValueError("invalid run ID")
    previous=BASE/"runs"/args.current
    new=BASE/"runs"/args.new
    if new.exists():
        raise FileExistsError(new)
    pid=int((previous/"serve.pid").read_text())
    proc=Path("/proc")/str(pid)
    if (proc/"fd/1").resolve()!=previous/"serve.log":
        raise ValueError("the previous run does not own the recorded process")
    cmd=(proc/"cmdline").read_bytes().decode().strip("\0").split("\0")
    parent_env=dict(item.split("=",1) for item in (proc/"environ").read_bytes().decode().split("\0") if "=" in item)
    model=cmd[cmd.index("serve")+1]
    if (cmd[cmd.index("--pipeline-parallel-size")+1]!="2" or cmd[cmd.index("--port")+1]!="18102"
            or cmd[cmd.index("--host")+1]!="127.0.0.1" or parent_env.get("MOE_LAYOUT")!="pp2"
            or parent_env.get("MOE_PP_CARDS","2,1")!="2,1"):
        raise ValueError("the recorded process is not the GPU 2/1 PP2 auxiliary")
    if not listening(18101) or not listening(18102):
        raise RuntimeError("expected both replicas to be ready before handover")
    metrics=get(18102,"metrics").decode()
    samples=re.findall(r'^vllm:num_requests_(?:running|waiting)(?:\{[^\n]*?\})?\s+([\d.eE+-]+)$',metrics,re.M)
    if not samples or any(float(s)!=0 for s in samples):
        raise RuntimeError(f"expected drained auxiliary request counters, saw {samples}")
    env={k:v for k,v in os.environ.items() if not k.startswith("MOE_")}
    launch_env={k:parent_env[k] for k in CORE if k in parent_env}
    baseline_sha=None
    if args.baseline:
        if not name.fullmatch(args.baseline):
            raise ValueError("invalid baseline run ID")
        launch_env,baseline_sha=baseline_env(BASE/"runs"/args.baseline,model)
    baseline_profile=launch_env.get("MOE_PP_BASE_PROFILE",parent_env.get("MOE_PP_BASE_PROFILE",parent_env.get("MOE_PROFILE","0")))
    launch_env.update(MOE_PP_MODE=args.mode,MOE_PP_BACKEND="bitmap",MOE_PP_BASE_PROFILE=baseline_profile,
                      MOE_PROFILE="1" if args.diag else baseline_profile)
    if args.diag:
        launch_env["MOE_PP_TRACE_DIR"]=str(new/"pp-rows")
        if args.profile_cost:
            launch_env["MOE_PP_PROFILE_COST"]="1"
            launch_env["MOE_PP_STAGE_DIR"]=str(new/"pp-stage-events")
        if args.mode=="native":
            launch_env.update(MOE_PP_SAMPLE_DIR=str(new/"activations"),MOE_PP_SAMPLES_PER_PHASE="3",
                              MOE_PP_STAGE_DIR=str(new/"pp-stage-events"))
    if args.mode=="C4":
        if not args.policy or not args.policy.is_file():
            raise ValueError("C4 requires an existing policy file")
        launch_env["MOE_PP_POLICY"]=str(args.policy.resolve())
    env.update(launch_env)
    command=["bash","launch/serve.sh",args.new,"pp2",model]
    info=dict(current=args.current,new=args.new,old_pid=pid,env=launch_env,baseline=args.baseline,baseline_command_sha256=baseline_sha,
              previous_profile_config=parent_env.get("MOE_PROFILE","0"),
              model=model,command=command,empty_aux_metrics=samples)
    if args.real_replays or args.extra_decode_replays:
        from plan_replays import choose
        sample_run=previous
        sample_env=parent_env
        if args.activation_source:
            if not name.fullmatch(args.activation_source):
                raise ValueError("invalid activation source run ID")
            sample_run=BASE/"runs"/args.activation_source
            sample_env=dict(line.split("=",1) for line in (sample_run/"launch.env").read_text().splitlines() if "=" in line)
        plan=choose(sample_run,Path(sample_env["MOE_PP_TRACE_DIR"]),Path(sample_env["MOE_PP_SAMPLE_DIR"]))
        if args.extra_decode_replays:
            candidates={case["shape"]:case for case in plan["candidates"]["decode"]}
            plan["selected"]=[candidates[key] for key in ("1r","4r")]
            plan["rule"]="two additional predeclared native decode shapes, 1r and 4r"
            info["wire_check_run"]=args.new+"-wire-check"
            if (BASE/"runs"/info["wire_check_run"]).exists():
                raise FileExistsError(info["wire_check_run"])
        for case in plan["selected"]:
            suffix=case["shape"] if args.extra_decode_replays else case["phase"]
            case["replay_run"]=args.new+"-replay-"+suffix
            if (BASE/"runs"/case["replay_run"]).exists():
                raise FileExistsError(case["replay_run"])
        info["replay_plan"]=plan
    print(json.dumps(info),flush=True)
    if args.preview:
        return
    subprocess.run(["bash","launch/stop.sh",args.current],check=True,cwd=BASE)
    t0=time.monotonic()
    while True:
        inventory=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.used",
                                           "--format=csv,noheader,nounits"],text=True).splitlines()
        mem={int(i):int(m) for i,m in (row.split(",") for row in inventory)}
        if all(mem[index]<300 for index in (2,1)) and not listening(18102):
            break
        if time.monotonic()-t0>180:
            raise TimeoutError(f"PP2 did not clear; last memory {mem}")
        time.sleep(1)
    drain_done=time.monotonic()
    if args.real_replays or args.extra_decode_replays:
        replay_env={k:v for k,v in env.items() if not k.startswith("MOE_")}
        replay_env.update(MOE_PP_BACKEND="bitmap",MOE_GROUP_PROFILE="0")
        cases=info["replay_plan"]["selected"]
        for case in cases:
            probe=["bash","cuda/probe_group.sh",case["replay_run"],"--sample",case["path"]]
            if case["phase"]=="mixed":
                probe+=["--sequence",*(r["path"] for r in cases)]
            case["exit_code"]=subprocess.run(probe,cwd=BASE,env=replay_env).returncode
            if case["exit_code"]!=0:
                print(f"replay {case['replay_run']} failed; retain the failed run and resume service",flush=True)
        if args.extra_decode_replays:
            inputs=sorted(path for path in Path(sample_env["MOE_PP_SAMPLE_DIR"]).glob("*.pt"))
            probe=["bash","cuda/check_real_wire.sh",info["wire_check_run"],*map(str,inputs)]
            info["wire_check_exit"]=subprocess.run(probe,cwd=BASE,env=replay_env).returncode
    start=time.monotonic()
    proc=subprocess.Popen(command,cwd=BASE,env=env,stdin=subprocess.DEVNULL,
                          stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
    for _ in range(600):
        if proc.poll() is not None:
            raise RuntimeError(f"new PP2 exited with {proc.returncode}; inspect {new}/serve.log")
        if listening(18102):
            break
        time.sleep(1)
    else:
        raise TimeoutError(f"readiness timeout; inspect {new}/serve.log")
    info.update(new_pid=proc.pid,previous_drain_s=drain_done-t0,replay_s=start-drain_done,readiness_s=time.monotonic()-start,
                main_ready=bool(listening(18101)))
    (new/"handover.json").write_text(json.dumps(info,indent=2)+"\n")
    print(json.dumps(info),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("current")
    cli.add_argument("new")
    cli.add_argument("mode",choices=("native","C0","C1","C2","C3","C4"))
    cli.add_argument("--diag",action="store_true")
    cli.add_argument("--profile-cost",action="store_true",help="time worker start, stop and trace export during a dedicated diagnostic")
    cli.add_argument("--preview",action="store_true")
    cli.add_argument("--policy",type=Path)
    cli.add_argument("--baseline",help="reuse this measured PP2 run's core flags when switching away from diagnostics")
    replays=cli.add_mutually_exclusive_group()
    replays.add_argument("--real-replays",action="store_true",
                         help="after draining, replay captured prefill/mixed/decode activations before restarting")
    replays.add_argument("--extra-decode-replays",action="store_true",help="replay the registered additional 1r/4r captures")
    cli.add_argument("--activation-source",help="use samples from this diagnostic run if stage timing was captured separately")
    switch(cli.parse_args())
