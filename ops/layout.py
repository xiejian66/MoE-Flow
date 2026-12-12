"""Start or stop one isolated measurement layout on the verified Vast host from WSL."""
import argparse
import hashlib
import inspect
import json
import re
import secrets
import shlex
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
ENGINE = "/workspace/moe/high-concurrency-20261211"
GATE = "/workspace/moe/h24-20261211"
W4 = ENGINE + "/qwen-experts-w4"
GROUPS = {"A0": ["ep8"], "A1": ["ep8"], "A2": ["ep7"], "A3": ["ep6"],
          "A4": ["ep6","ep2"], "A5": ["ep6","pp2"],
          "B4": ["pp01","pp23","pp45","pp67"]}


def remote(cmd, check=True, *, retry_safe=False, payload=None):
    argv = ["bash", str(ROOT/"ops/remote.sh"), cmd]
    attempts = 5 if retry_safe else 1
    for attempt in range(attempts):
        result = subprocess.run(argv, input=payload, stdout=subprocess.PIPE)
        if result.returncode != 255 or attempt + 1 == attempts:
            break
        time.sleep(3 * (attempt + 1))
    if check or result.returncode == 255:
        result.check_returncode()
    return result.stdout.decode()


def sync_gateway():
    # Install the sources used by the upcoming gateway process on its host.
    for name in ("gateway/serve.py","ops/start-gateway.sh"):
        raw=(ROOT/name).read_bytes().replace(b"\r\n",b"\n")
        digest=hashlib.sha256(raw).hexdigest()
        dest=shlex.quote(f"{GATE}/{name}")
        cmd=(f"set -eu; dst={dest}; tmp=$(mktemp \"$dst.XXXXXX\"); "
             "trap 'rm -f -- \"$tmp\"' EXIT; cat >\"$tmp\"; "
             f"test \"$(sha256sum \"$tmp\" | cut -d' ' -f1)\" = {digest}; "
             "chmod --reference=\"$dst\" \"$tmp\"; mv -f -- \"$tmp\" \"$dst\"")
        remote(cmd, retry_safe=True, payload=raw)


def verify_live(config, gateway=None):
    rid = config["run_id"]
    gateway = gateway or rid+"-gateway"
    if not all(re.fullmatch("[A-Za-z0-9_-]+", x) for x in (rid, gateway)):
        raise ValueError("invalid run_id")
    checks = ["set -eu", f'gw=$(cat {GATE}/runs/{gateway}/gateway.pid)',
              f'''tr '\\0' '\\n' <"/proc/$gw/cmdline" | grep -Fxq 'runs/{gateway}/routes.jsonl' ''',
              "curl -fsS --max-time 5 http://127.0.0.1:8000/state >/dev/null"]
    for port, group in enumerate(GROUPS[config["layout"]], 18101):
        path = f"{ENGINE}/runs/{rid}-{group}"
        checks.extend([f'pid=$(cat {path}/serve.pid)',
                       f'test "$(readlink /proc/$pid/fd/1)" = {path}/serve.log',
                       f"curl -fsS --max-time 5 http://127.0.0.1:{port}/v1/models >/dev/null"])
    remote("\n".join(checks), retry_safe=True)


def _directory(directory, rid):
    if not re.fullmatch("[A-Za-z0-9_-]+", rid):
        raise ValueError("invalid run_id")
    if directory.resolve() != ROOT/"runs"/rid or directory.is_symlink():
        raise ValueError(f"deployment path does not match {rid}")


def _dispatch(control, command):
    # Serialize dispatch, claim and cancellation on this one launch directory.
    # SSH can drop after mkdir, before nohup, or after the child started.
    marker = hashlib.sha256(command.encode()).hexdigest()
    background = f"""set +e
set -u
exec 9<{control} || exit 1
flock -x -w 30 9 || exit 1
test "$(cat {control}/sha256)" = {marker} || exit 1
if test -e {control}/started || test -e {control}/cancel; then exit 0; fi
echo "$$" > {control}/started || exit 1
exec 9<&-
(
{command}
)
result=$?
echo "$result" > {control}/exit.tmp && mv {control}/exit.tmp {control}/exit
exit "$result" """
    return f"""set -eu
mkdir -p {control}
test "$(realpath -e {control})" = {control}
exec 9<{control}
flock -x -w 30 9
if ! test -e {control}/sha256; then
    echo {marker} > {control}/sha256.tmp
    mv {control}/sha256.tmp {control}/sha256
fi
test "$(cat {control}/sha256)" = {marker}
test ! -e {control}/cancel
if ! test -e {control}/started && ! test -e {control}/exit; then
    nohup bash -c {shlex.quote(background)} >>{control}/launch.log 2>&1 </dev/null 9<&- &
fi"""


def launch(config, directory):
    layout = config["layout"]
    groups = GROUPS[layout]
    rid = config["run_id"]
    _directory(directory, rid)
    if directory.exists():
        raise FileExistsError(directory)
    control = f"{GATE}/runs/{rid}-launch"
    nonce = secrets.token_hex(16)
    q = shlex.quote
    model = config.get("model") or (W4 if layout != "A0" else "/workspace/moe/models/Qwen3-30B-A3B-Instruct-2507")
    ports = list(range(18101,18101+len(groups)))
    check = remote("nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits", retry_safe=True)
    gpus = [tuple(map(int, line.split(","))) for line in check.splitlines()]
    if sorted(i for i, _ in gpus) != list(range(8)):
        raise RuntimeError("expected eight physical GPUs")
    occupied = [(i, mib) for i, mib in gpus if not 0 <= mib <= 30]
    if occupied:
        raise RuntimeError(f"GPU memory is occupied; active processes must drain before launch: {occupied}")
    sync_gateway()
    expected = config.get("remote_sources_sha256", {})
    if expected:
        command = "sha256sum -- " + shlex.join(list(expected))
        actual = dict((name, digest) for digest, name in
                      (line.split("  ", 1) for line in remote(command, retry_safe=True).splitlines()))
        if actual != expected:
            raise ValueError(f"deployed source changed: {[name for name in expected if actual.get(name) != expected[name]]}")
    names = {g:f"{rid}-{g}" for g in groups}
    commands = []
    for group,port in zip(groups,ports):
        env = {**config.get("env", {}), **config.get("group_env", {}).get(group, {})}
        engine_layout=group
        if layout=="B4":
            engine_layout="pp2"
            env.update(MOE_PORT=str(port), MOE_PP_CARDS=",".join(group[2:]))
        if any(not re.fullmatch(r"MOE_[A-Z0-9_]+", k) for k in env):
            raise ValueError("invalid experiment environment key")
        argv = ["env", *(f"{k}={v}" for k,v in env.items()), "bash", "launch/serve.sh",
                names[group], engine_layout, model]
        commands.extend([f"test ! -e {control}/cancel",
                         f"nohup {shlex.join(argv)} </dev/null >/dev/null 2>&1 &",
                         f"pid=$!; echo \"$pid\" > {control}/{group}.spawn"])
        if layout=="B4":
            # Spread the four checkpoint loads and graph warmups across time.
            commands.append(f"for i in $(seq 1 180); do test ! -e {control}/cancel; "
                            f"if curl -fsS --max-time 3 http://127.0.0.1:{port}/v1/models >/dev/null 2>&1; "
                            "then break; fi; kill -0 \"$pid\"; sleep 5; done; "
                            f"curl -fsS --max-time 3 http://127.0.0.1:{port}/v1/models >/dev/null")
    gate_id = rid+"-gateway"
    policy = config.get("policy","static")
    weights = config.get("weights",[3,1] if len(groups)==2 else [1]*len(groups))
    if len(weights) != len(groups):
        raise ValueError("number of weights differs from replica count")
    gw = ["bash","ops/start-gateway.sh",gate_id,"--policy",policy]
    labels = ["main","aux"] if len(groups)==2 else groups
    for label, port, weight in zip(labels,ports,weights):
        gw.extend(["--replica", f"{label},{port},{weight}"])
    if "calibration" in config:
        gw.extend(["--calibration",config["calibration"]])
    command = (f"set -eu\nlaunch_nonce={nonce}\ncd {q(ENGINE)}\ntest -r {q(model+'/config.json')}\n" +
               "\n".join(f"test ! -e runs/{q(name)}" for name in names.values()) +
               f"\ntest ! -e {q(GATE+'/runs/'+gate_id)}\n"
               "listeners=$(ss -ltnH)\n"
               "if printf '%s\\n' \"$listeners\" | awk '{print $4}' | grep -Eq ':(8000|1810[1-4])$'; "
               "then echo 'service port busy' >&2; exit 1; fi\n" +
               f'echo "$launch_nonce" > {control}/owner\n' +
               "\n".join(commands) + f"\ncd {q(GATE)}\ntest ! -e {control}/cancel\n" + shlex.join(gw))
    directory.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=directory.parent) as tmp:
        staged = Path(tmp)/"deployment"
        staged.mkdir()
        (staged/"layout.json").write_text(json.dumps(config, indent=2))
        (staged/"launch.remote.sh").write_text(command+"\n")
        if directory.exists():
            raise FileExistsError(directory)
        staged.rename(directory)
    started = time.monotonic()
    marker = hashlib.sha256(command.encode()).hexdigest()
    remote(_dispatch(control, command), retry_safe=True)
    probes = [f'test -s {GATE}/runs/{gate_id}/gateway.pid && '
              f'kill -0 "$(cat {GATE}/runs/{gate_id}/gateway.pid)" 2>/dev/null']
    for group, port in zip(groups,ports):
        pth = ENGINE+"/runs/"+names[group]
        probes.append(f'test -e {pth}/serve.pid && kill -0 "$(cat {pth}/serve.pid)" 2>/dev/null')
    alive = " && ".join(probes)
    probes = [f"curl -fsS --max-time 4 http://127.0.0.1:{p}/v1/models >/dev/null" for p in ports]
    probes.append("curl -fsS --max-time 4 http://127.0.0.1:8000/state >/dev/null")
    status = (f"set -eu; test \"$(cat {control}/sha256)\" = {marker}; "
              f"for i in $(seq 1 {960 if layout == 'B4' else 240}); do "
              f"test ! -e {control}/cancel; "
              f"if test \"$i\" -gt 8 && ! test -s {control}/started; then "
              f"tail {control}/launch.log >&2; exit 1; fi; "
              f"if test -s {control}/exit; then "
              f"if test \"$(cat {control}/exit)\" != 0; then tail {control}/launch.log >&2; exit 1; fi; "
              f"if ! ( {alive} ); then echo service-exited >&2; exit 1; fi; "
              f"if {' && '.join(probes)}; then echo ready; exit 0; fi; fi; sleep 5; done; "
              "echo readiness-timeout >&2; exit 1")
    time.sleep(10)
    remote(status, retry_safe=True)
    verify_live(config)
    (directory/"ready.json").write_text(json.dumps(dict(wait_s=time.monotonic()-started)))


def _release(engine, gate, rid, groups, gateway, marker, nonce):
    """Run over SSH stdin. Only the existing project scripts may signal a verified PID."""
    import fcntl
    import os
    from pathlib import Path
    import subprocess
    import time

    engine, gate = Path(engine), Path(gate)
    control = gate/"runs"/(rid+"-launch")
    if control.resolve() != control:
        raise ValueError("unexpected launch control directory")
    if nonce:
        # A cancelled, never-dispatched run also needs a tombstone. A delayed
        # SSH retry must not start a service after this stop has returned.
        control.mkdir(exist_ok=True)
        fd = os.open(control, os.O_RDONLY | os.O_DIRECTORY)
        try:
            deadline = time.monotonic()+35
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(.2)
            sha = control/"sha256"
            if not sha.exists() and not (control/"started").exists():
                sha.write_text(marker+"\n")
            if sha.read_text().strip() != marker:
                raise ValueError("different remote launch command")
            (control/"cancel").touch()
            started = (control/"started").exists()
        finally:
            os.close(fd)
    else:
        # Existing development launches predate cancellation. Their wrapper
        # must finish before we can safely enumerate the final set of children.
        if (control/"sha256").read_text().strip() != marker:
            raise ValueError("different legacy launch command")
        started = True

    deadline = time.monotonic()+180
    if started:
        while not (control/"exit").is_file() or not (control/"exit").stat().st_size:
            if time.monotonic() >= deadline:
                raise RuntimeError(f"launch is not quiescent: {control}")
            time.sleep(1)
        result_code = int((control/"exit").read_text().strip())

    owner = control/"owner"
    owned = not nonce or (owner.exists() and owner.read_text().strip() == nonce)
    if nonce and not owned and (owner.exists() or (started and result_code == 0)):
        raise ValueError("deployment owner mismatch")

    def live(pid):
        if not pid.isdecimal() or int(pid) <= 1:
            raise ValueError(f"invalid service PID {pid!r}")
        try:
            return (Path("/proc")/pid/"stat").read_text().rsplit(") ", 1)[1][0] != "Z"
        except (FileNotFoundError, ProcessLookupError):
            return False

    def service(base, name, group):
        folder = base/"runs"/name
        if folder.resolve() != folder:
            raise ValueError(f"unexpected service directory {folder}")
        pidfile = folder/("serve.pid" if group else "gateway.pid")
        spawn = control/f"{group}.spawn"
        child = spawn.read_text().strip() if group and nonce and spawn.exists() else None
        if not pidfile.exists() or not pidfile.stat().st_size:
            if child and live(child):
                return "starting"
            return None
        pid = pidfile.read_text().strip()
        if child and pid != child:
            raise ValueError(f"launch and service PIDs disagree for {name}")
        if not live(pid):
            return None
        proc = Path("/proc")/pid
        try:
            args = (proc/"cmdline").read_bytes().split(b"\0")
            log = folder/("serve.log" if group else "gateway.log")
            expected = b"serve" if group else f"runs/{name}/routes.jsonl".encode()
            if (expected in args and os.readlink(proc/"fd/1") == str(log)
                    and os.readlink(proc/"cwd") == str(base)):
                return pid
        except (FileNotFoundError, ProcessLookupError):
            if not live(pid):
                return None
            raise
        if not live(pid):
            return None
        # The child is briefly a shell between publishing serve.pid and exec.
        if child == pid and b"launch/serve.sh" in args and name.encode() in args:
            return "starting"
        raise ValueError(f"PID identity mismatch for {name}")

    targets = [(gate, gateway, None), *((engine, rid+"-"+g, g) for g in groups)]
    if owned:
        for base, name, group in targets:
            pid = service(base, name, group)
            while pid == "starting":
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"child never published a service PID: {name}")
                time.sleep(.5)
                pid = service(base, name, group)
            if pid:
                script = "launch/stop.sh" if group else "ops/stop-gateway.sh"
                result = subprocess.run(["bash", script, name], cwd=base)
                if result.returncode and service(base, name, group):
                    result.check_returncode()

    # A zero return from kill only confirms signal delivery. Require process
    # exit, no listening service ports and eight idle physical cards.
    deadline = time.monotonic()+180
    while True:
        alive = [name for base, name, group in targets if owned and service(base, name, group)]
        ports = set()
        for path in (Path("/proc/net/tcp"), Path("/proc/net/tcp6")):
            if path.name == "tcp6" and not path.exists():
                continue
            for line in path.read_text().splitlines()[1:]:
                cols = line.split()
                port = int(cols[1].rsplit(":", 1)[1], 16)
                if cols[3] == "0A" and port in (8000, 18101, 18102, 18103, 18104):
                    ports.add(port)
        data = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used",
                                        "--format=csv,noheader,nounits"], text=True, timeout=20)
        gpus = [tuple(map(int, line.split(","))) for line in data.splitlines()]
        if sorted(i for i, _ in gpus) != list(range(8)):
            raise RuntimeError("incomplete physical GPU inventory")
        if not alive and not ports and all(0 <= mib <= 30 for _, mib in gpus):
            return dict(run_id=rid, gateway=gateway, launch_sha256=marker,
                        memory_used_mib=dict(gpus), stopped_at_ns=time.time_ns())
        if time.monotonic() >= deadline:
            raise RuntimeError(f"incomplete service cleanup: {alive=}, {ports=}, {gpus=}")
        time.sleep(2)


def stop(directory, gateway=None):
    config = json.loads((directory/"layout.json").read_text())
    rid = config["run_id"]
    _directory(directory, rid)
    groups = GROUPS[config["layout"]]
    gateway = gateway or rid+"-gateway"
    if not re.fullmatch("[A-Za-z0-9_-]+", gateway):
        raise ValueError("invalid gateway ID")
    command = (directory/"launch.remote.sh").read_text().removesuffix("\n")
    marker = hashlib.sha256(command.encode()).hexdigest()
    owner = re.search(r"^launch_nonce=([0-9a-f]{32})$", command, re.M)
    params = [ENGINE, GATE, rid, groups, gateway, marker, owner[1] if owner else None]
    payload = (inspect.getsource(_release)+"\nimport json, sys\n"
               "print(json.dumps(_release(*json.loads(sys.argv[1]))))\n").encode()
    receipt = json.loads(remote(shlex.join(["/usr/bin/python3", "-", json.dumps(params)]),
                                retry_safe=True, payload=payload))
    if (receipt["run_id"], receipt["gateway"], receipt["launch_sha256"]) != (rid, gateway, marker):
        raise ValueError("wrong release receipt")
    memory = receipt["memory_used_mib"]
    if set(memory) != {str(i) for i in range(8)} or not all(0 <= v <= 30 for v in memory.values()):
        raise ValueError("incomplete or busy GPU release receipt")
    # A frozen run has a unique prefix shared by all its service records.
    scope = [rid] if config.get("contract_sha256") and gateway == rid+"-gateway" and re.fullmatch(
        r"(?:formal|challenge|heldout|B4-recheck)-[a-zA-Z0-9_-]+",rid) else []
    for attempt in range(5):
        result = subprocess.run(["bash", str(ROOT/"ops/recover.sh"), *scope], cwd=ROOT)
        if result.returncode == 0:
            if scope:
                expected = [gateway, rid+"-launch", *(rid+"-"+g for g in groups)]
                if any(not (ROOT/"runs"/name).is_dir() for name in expected):
                    # Startup may have failed before all workers were created.
                    subprocess.run(["bash", str(ROOT/"ops/recover.sh")], cwd=ROOT, check=True)
            temp = directory/"shutdown.tmp"
            temp.write_text(json.dumps(receipt, indent=2)+"\n")
            temp.replace(directory/"shutdown.json")
            return
        if result.returncode not in {10, 12, 19, 23, 24, 30, 255} or attempt == 4:
            result.check_returncode()
        time.sleep(5)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest="action", required=True)
    start = s.add_parser("start")
    start.add_argument("config", type=Path)
    end = s.add_parser("stop")
    end.add_argument("directory", type=Path)
    a = p.parse_args()
    if a.action == "start":
        config = json.loads(a.config.read_text())
        launch(config, ROOT/"runs"/config["run_id"])
    else:
        stop(a.directory)
