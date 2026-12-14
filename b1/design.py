"""B1 configuration builder. Print launch arguments without starting workers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

APP = Path(__file__).resolve().parent
ROOT = APP.parent
VENV = Path(os.environ.get("VIRTUAL_ENV", sys.prefix))
MODEL = Path(os.environ.get("MOE_MODEL", "qwen-experts-w4"))


def check(valid, message):
    if not valid:
        raise ValueError(message)


DEFAULT = [1,2,4,8,16,24,32,40,48,56,64]
EXTRA = (19,21,22)
EXTENDED = sorted([*DEFAULT, *EXTRA])
COMPACT = (22,26)
PREFILL = [1,2,4,*range(8,129,8)]
MIXED = [*PREFILL,152,160]


def extra(cfg):
    return COMPACT if cfg.get("grid") == "H" else EXTRA


def decode_grid(cfg):
    return sorted([*DEFAULT, *extra(cfg)]) if cfg["graph"] else DEFAULT


PORT = {"ep6":18101, "pp2":18102}
LAYOUTS = {"main":"ep6", "aux":"pp2"}
ROLES = {"ep6":[0,3,4,5,6,7], "pp2":[2,1]}
REPLICAS = ["main,18101,3","aux,18102,1"]
R_MODE = {"Rprobe":"probe", "Rshadow":"shadow", "R":"active"}
P_MODE = {"Pprobe":"probe", "P":"active", "Pobserve":"observe"}
C_MODE = {"Ctrace":"trace", "C":"fixed", "Cvalid":"valid", "D":"deferred", "Dvalid":"deferred_valid"}
TOOLS = {"B","F","G","H","A","U","M","E","L","N","S","T","J","EPtrace","K",*R_MODE,*P_MODE,*C_MODE}


def identity(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def validate_roles(groups):
    check(set(groups)==set(ROLES) and all(len(groups[g])==len(ROLES[g]) for g in ROLES)
          and sorted(groups["ep6"]+groups["pp2"])==list(range(8)), "overlap or wrong layout")


def select(options, allowed, default="off"):
    hits = options & set(allowed)
    check(len(hits)<=1, "incompatible switches")
    return allowed[next(iter(hits))] if hits else default


def case(label, window, live=False):
    parts = label.split("+")
    options = set(parts)
    check(len(parts)==len(options) and options<=TOOLS, "invalid or duplicate B1 option: "+label)
    check("B" not in options or len(parts)==1,"B is the untouched baseline")
    check(not {"G","H"} <= options, "one PP decode grid only")
    r,p,c = select(options,R_MODE),select(options,P_MODE),select(options,C_MODE)
    dev = r=="probe" or p=="probe"
    check(not (p=="probe" and options-{"U","E","L"}!={"Pprobe"}), "isolate prefill calibration")
    check(r=="off" or "F" not in options,"frozen assignment conflicts with R")
    check(window!="short" or r=="off" and p=="off","7.5/s calibration cannot transfer to 10/s")
    check(window!="long" or (not dev and c!="trace" and p!="observe" and r!="shadow"),
          "no diagnostics in a formal window")
    check("T" not in options or not options.intersection({"A","M","P","Pobserve","G","H","N"}),
          "isolate PP2 half prefill from other scheduling and graph changes")
    if "J" in options:
        check("M" in options and options<={"M","J","S","Ctrace",*R_MODE}
              and (("S" in options)==("Ctrace" in options))
              and ("S" not in options or r=="off"),
              "use J with M and native feedback only, diagnostic requires S+Ctrace")
    measure = select(options,{"S":"stages","N":"nodes"})
    eptrace = "EPtrace" in options
    if measure!="off":
        check(window=="screen" and not live and c=="trace" and options<={"S","N","Ctrace","M","T","J"},
              "stage and node tracing only for independent Ctrace diagnostics")
    if eptrace:
        check(window=="screen" and not live and options<={"EPtrace","L","E"},
              "use EPtrace only on the native or E/L diagnostic screen")
    if r == "off" and ("F" in options or (not live and not dev and "B" not in options)):
        r = "fixed"
    return dict(label=label, window="rdev" if r=="probe" else ("dev" if dev else window), route=r, prefill=p,
                graph=bool(options & {"G","H"}), grid=select(options,{"G":"G","H":"H"}),
                balance="A" in options, half="T" in options, ready="J" in options, narrow="U" in options, mixed="M" in options, ep_pack="E" in options,
                ep_reduce="L" in options, ep_trace=eptrace, stage_trace=measure, communication=c, kernel="K" in options)


def runtime():
    # Do not carry a previous experiment's plugins, parallel flags or NCCL overrides into the pair.
    env = {k:v for k,v in os.environ.items() if k in ("HOME","USER","PATH","LANG","LC_ALL",
           "LD_LIBRARY_PATH","CUDA_HOME","TMPDIR","XDG_CACHE_HOME","CUDA_CACHE_PATH",
           "NVIDIA_DRIVER_CAPABILITIES","NVIDIA_VISIBLE_DEVICES")}
    env.update(PATH=str(VENV/"bin")+":"+env.get("PATH","/usr/bin:/bin"), PYTHONNOUSERSITE="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", NO_PROXY="127.0.0.1,localhost",
               no_proxy="127.0.0.1,localhost", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    return env


def engine(layout, cfg, cards, log, costs=None, kernel_group="pp2"):
    check(layout in PORT, "unsupported layout")
    check(len(cards)==len(ROLES[layout]) and len(set(cards))==len(cards),"bad card count")
    port = PORT[layout]
    args = [str(VENV/"bin/vllm"), "serve", str(MODEL), "--served-model-name","qwen",
            "--host","127.0.0.1","--port",str(port),"--api-server-count","1",
            "--enable-request-id-headers","--disable-log-requests","--dtype","bfloat16",
            "--max-model-len","8192","--max-num-batched-tokens","1024","--max-num-seqs","64",
            "--gpu-memory-utilization","0.90","--disable-prefix-caching"]
    args += (["--pipeline-parallel-size","2","--distributed-executor-backend","mp"]
             if layout=="pp2" else ["--data-parallel-size","6","--enable-expert-parallel",
                                    "--all2all-backend","allgather_reducescatter"])
    args += ["--master-port",str(port+1000),"--data-parallel-address","127.0.0.1",
             "--data-parallel-rpc-port",str(port+2000)]
    env = dict(MOE_LAYOUT=layout, MOE_EVENT_DIR=str(log), MOE_PROFILE="1", MOE_EAGER="0",
               B1_ENGINE_ROOT=str(ROOT), CUDA_DEVICE_ORDER="PCI_BUS_ID",
               CUDA_VISIBLE_DEVICES=",".join(cards), TORCHINDUCTOR_COMPILE_THREADS="1",
               MAX_JOBS="2", OMP_NUM_THREADS="1", PYTHONPATH=os.pathsep.join(map(str,[
                   APP/"hooks",APP,ROOT/"engine",ROOT/"cuda"])))
    if layout=="pp2":
        args += ["--worker-cls","moe_pp_worker.BoundaryWorker"]
        env.update(MOE_PP_MODE="native", B1_PP_TRANSPORT=cfg["communication"])
        if cfg.get("ready"):
            env["B1_PP_READY"]="1"
            if cfg["stage_trace"]=="stages":
                env["B1_PP_READY_TRACE"]="1"
        compilation = {}
        if cfg["graph"]:
            compilation["decode_cudagraph_capture_request_sizes"] = decode_grid(cfg)
        if cfg.get("mixed"):
            compilation["prefill_cudagraph_capture_token_sizes"] = MIXED
        if compilation:
            args += ["--compilation-config",json.dumps(compilation,separators=(",",":"))]
        if cfg.get("half"):
            args += ["--scheduler-cls","pphalf.HalfPP2Scheduler","--async-scheduling"]
        if cfg.get("balance"):
            args += ["--scheduler-cls","ppbalance.BalancedPP2Scheduler","--async-scheduling"]
    elif cfg["prefill"]!="off":
        env["B1_PREFILL_MODE"] = cfg["prefill"]
        if cfg["prefill"]=="probe":
            env["B1_P_PADDING"]="1"
            if not (cfg.get("ep_pack") or cfg.get("ep_reduce")):
                env["B1_P_COLLECTIVES"]="1"
        if cfg["prefill"]=="active":
            check(costs is not None, "need EP6 costs")
            env["B1_PREFILL_COSTS"] = str(costs)
        args += ["--scheduler-cls","prefill.scheduler.AsyncPrefillScheduler","--async-scheduling"]
    if layout=="ep6" and cfg.get("ep_pack"):
        env["B1_EP_PACK"]="1"
    if layout=="ep6" and cfg.get("ep_reduce"):
        env["B1_EP_REDUCE"]="1"
    if layout=="ep6" and cfg.get("ep_trace"):
        env["B1_EP_TIMING"]="1"
    if layout=="ep6" and cfg.get("narrow"):
        args += ["--compilation-config",json.dumps(
            dict(max_prefill_cudagraph_capture_tokens=32),separators=(",",":"))]
    if cfg["kernel"] and layout==kernel_group:
        env.update(B1_K="on", B1_K_COUNT="1" if cfg.get("kernel_count") else "0",
                   B1_K_LIB=str(APP/"kernel/libb1k.so"),
                   B1_K_PROOF=str(APP/"kernel/proof.json"))
    profile = dict(profiler="torch",torch_profiler_dir=str(log/"trace"),
                   torch_profiler_record_shapes=True, torch_profiler_with_stack=False,
                   torch_profiler_use_gzip=True, ignore_frontend=True)
    args += ["--profiler-config",json.dumps(profile,separators=(",",":"))]
    if layout=="pp2" and cfg.get("stage_trace","off")!="off":
        check(cfg["communication"]=="trace" and cfg["window"]=="screen","invalid PP trace")
        env["MOE_PP_STAGE_DIR"]=str(log/"stages")
        if cfg["stage_trace"]=="nodes":
            env["B1_PP_NODES"]="1"
            args=["/usr/local/bin/nsys","profile","--trace=cuda","--cuda-graph-trace=node",
                  "--capture-range=cudaProfilerApi","--capture-range-end=stop","--kill=none",
                  "--wait=all","--sample=none","--cpuctxsw=none","--output="+str(log/"decoder"),*args]
    return args, env


def route_id(session, cfg, kg):
    return identity([session, cfg["grid"], cfg["ep_pack"], cfg["ep_reduce"], cfg["balance"],cfg["half"],cfg["ready"], cfg["mixed"], cfg["narrow"], cfg["prefill"], cfg["communication"],
                     kg if cfg["kernel"] else "off", "7.5/127-128/256"])


def preview():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["B", "M", "M+J", "M+J+R"], default="M+J+R")
    label = parser.parse_args().case
    cfg = case(label, "long", live=True)
    validate_roles(ROLES)
    result = {"case": label, "route": cfg["route"], "replicas": REPLICAS}
    for layout, cards in ROLES.items():
        args, env = engine(layout, cfg, list(map(str, cards)), Path("runs")/layout)
        result[layout] = {"args": args, "env": env}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    preview()
