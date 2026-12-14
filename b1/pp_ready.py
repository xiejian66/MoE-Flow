"""J. Optional two-process READY before native feedback. Linux, PP2, vLLM 0.34.0.

No CUDA import at interpreter startup. No packet, subgroup, queue or mask changes.
"""
import atexit
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import secrets
import select
import socket
import struct
import sys
import time

MODEL="vllm.v1.worker.gpu.model_runner"
PP="vllm.v1.worker.gpu.pp_utils"
SHA={MODEL:"25d555c2d2b7d25bea48bba4696d47f343a228eab29ef2631f231d60128817f2",
     PP:"cad8abbdfa94d52d541adb39c0f06b5d24f8d4f31c5953efb2376c4ca17bd4c7"}
GRID=[1,2,4,*range(8,129,8),152,160]
SLOTS=8
STARTUP=8
BUDGET_NS=3_000_000
# opcode, connection ID, source execute tick, slot, generation, batch digest
WIRE=struct.Struct("!c16sQBQ16s")
ZERO=bytes(16)


def install(patches):
    if os.getenv("MOE_LAYOUT")!="pp2" or os.getenv("MOE_PP_MODE")!="native" or (
            os.getenv("B1_PP_TRANSPORT","off") not in ("off","trace")):
        raise ValueError("J requires native PP2, optionally Ctrace")
    if any("from pp_ready import begin" in add for _,add in patches.get(MODEL,())):
        raise ValueError("duplicate J hooks")
    patches.setdefault(MODEL,[]).extend([
        ("            self.draft_tokens_handler.begin_step(scheduler_output)",
         "            from pp_ready import begin as b1_ready_begin\n"
         "            b1_ready_begin(self)\n"),
        ("            block_tables, slot_mappings = self.prepare_attn(input_batch)",
         "            if (ready := getattr(self.pp_handler, '_b1_ready', None)) is not None:\n"
         "                ready.prepare(input_batch, batch_desc.cg_mode.name)\n"),
    ])
    stamp=("        ready = getattr(self, '_b1_ready', None)\n"
           "        if ready is not None:\n            ready.enter()\n")
    mark="            if ready is not None:\n                ready.submit(self, input_batch)\n"
    skip="            if ready is not None:\n                ready.finish('mask')\n"
    finish="            if ready is not None:\n                ready.finish()\n"
    patches.setdefault(PP,[]).extend([
        ("        need_sampled_mask = compute_need_sampled_mask(input_batch)",stamp),
        ("        if compute_need_sampled_mask(input_batch) is None:",stamp),
        ("            # Leave this step's reserved slot as None.",skip),
        ("            # No request needs sampled outputs for a subsequent decode step.",skip),
        ("            torch.distributed.broadcast(\n                sampled_tokens, src=",mark),
        ("            torch.distributed.broadcast(\n                sampled_token_ids.contiguous(),",mark),
        ("            event = self.broadcast_stream.record_event()",finish),
        ("            for tensor in (sampled_token_ids, num_sampled, num_rejected):",finish),
    ])


def fingerprint(b):
    # Include request order and scheduler offsets so a skipped or reused slot
    # cannot accidentally agree just because physical dimensions match.
    x=hashlib.blake2b(digest_size=16,person=b"b1-J-v1")
    x.update(struct.pack("!II",int(b.num_reqs),int(b.num_tokens_after_padding)))
    x.update(json.dumps(b.req_ids,ensure_ascii=True,separators=(",",":")).encode())
    x.update(b.num_computed_tokens_np.tobytes())
    x.update(b.num_scheduled_tokens.tobytes())
    return x.digest()


def decode(b,mode):
    return bool(mode=="FULL" and not b.has_prefill and b.decode_graph_eligible
        and not b.num_draft_tokens and b.num_reqs==b.num_tokens==len(b.req_ids)
        and 0<b.num_reqs<=b.num_tokens_after_padding and
        b.num_scheduled_tokens.tolist()==[1]*b.num_reqs and
        not b.is_prefilling_np.any() and not b.has_structured_output_reqs)


def require(cond,reason):
    if not cond:
        raise ValueError(reason)


def address(token):
    require(type(token) is bytes and len(token)==16,"address")
    return b"\x00b1-J-"+token.hex().encode()


class Lane:
    """Single owner in each process. Socket loss never removes an NCCL call."""
    def __init__(self,rank,store,cuda,handler,root,*,trace=False,reason=None):
        self.rank=rank
        self.store=store
        self.cuda=cuda
        self.handler=handler
        self.prefix="b1-J-v1/pp2/"
        self.step=self.prepared=self.last=self.streak=0
        self.current=None
        self.tag=ZERO
        self.session=ZERO
        self.gen=[0]*SLOTS
        self.busy={}
        self.pending={}
        self.released=set()
        self.cursor=0
        self.events=[]
        self.done=[]
        self.sock=None
        self.state="init"
        self.count=Counter()
        self.reason=None
        self.directory=Path(root)/"ready"
        self.directory.mkdir(parents=True,exist_ok=True)
        self.path=self.directory/f"pp-{rank}.json"
        self.trace=trace
        self.out=self.path.with_suffix(".jsonl").open("xb",buffering=0)
        self.pid=os.getpid()
        if reason:
            self.off(reason)
        self.snapshot()

    def snapshot(self):
        tmp=self.path.with_suffix(f".{self.pid}.tmp")
        tmp.write_text(json.dumps(dict(schema=1,rank=self.rank,pid=self.pid,
            state=self.state,reason=self.reason,session=self.session.hex(),step=self.step,
            counters=dict(self.count),pending=len(self.pending),busy=len(self.busy),
            slots=SLOTS,startup=STARTUP,budget_ns=BUDGET_NS,trace=self.trace))+"\n")
        tmp.replace(self.path)

    def off(self,why):
        if self.state!="off":
            self.state="off"
            self.reason=why
            self.count["disabled"]+=1
        # Keep IPC and local event owners alive for previously submitted waits.
        if self.sock is not None:
            self.sock.close()
            self.sock=None

    def start(self):
        self.step+=1
        self.current=None
        self.full=False
        self.sequence=-1
        self.kind="skip"
        self.slot=-1
        self.generation=0
        self.ready_ns=self.act_ns=self.wait_ns=0
        self.tag=ZERO
        if self.state=="active":
            self.service()

    def prepare(self,b,mode):
        self.prepared+=1
        self.current=b
        self.sequence=self.step
        self.full=decode(b,mode)
        if self.state not in ("active","off"):
            try:
                self.connect()
            except (OSError,ValueError,RuntimeError,TypeError,AttributeError) as e:
                self.off("startup_"+type(e).__name__)
            if self.prepared>=STARTUP and self.state!="active":
                self.off("handshake_timeout")
        if self.full:
            self.tag=fingerprint(b)

    def send(self,payload):
        # Connected Linux datagrams preserve boundaries. Never block the peer.
        return self.sock.send(payload)==len(payload)

    def recv(self):
        try:
            data,source=self.sock.recvfrom(4096)
        except BlockingIOError:
            return None
        require(source==address(self.peer),"peer")
        return data

    def connect(self):
        # Only startup uses the existing store. No process group or barrier.
        # Keep event handles in a direct random-address Unix datagram.
        if self.state=="init":
            self.local=secrets.token_bytes(16)
            self.sock=socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM)
            self.sock.setblocking(False)
            self.sock.bind(address(self.local))
            require(self.sock.fileno()<1024,"fd_range")
            if not self.rank:
                self.store.set(self.prefix+"offer",self.local)
            self.state="offer"
        if self.state=="offer":
            name=self.prefix+("offer" if self.rank else "reply/"+self.local.hex())
            if not self.store.check([name]):
                return
            self.peer=self.store.get(name)
            self.sock.connect(address(self.peer))
            p0,p1=(self.peer,self.local) if self.rank else (self.local,self.peer)
            self.session=hashlib.sha256(p0+p1).digest()[:16]
            if self.rank:
                with self.cuda.device(self.handler.device):
                    for _ in range(SLOTS):
                        e=self.cuda.Event(enable_timing=False,interprocess=True)
                        e.record(self.handler.broadcast_stream)
                        self.events.append(e)
                    handles=[e.ipc_handle() for e in self.events]
                require(all(len(h)==64 for h in handles),"handle_width")
                require(self.send(b"H"+self.session+b"".join(handles)),"hello")
                self.store.set(self.prefix+"reply/"+p0.hex(),p1)
                self.state="commit"
            else:
                self.state="hello"
        data=self.recv()
        if data is None:
            return
        if self.state=="hello":
            require(len(data)==17+64*SLOTS and data[:17]==b"H"+self.session,"hello")
            with self.cuda.device(self.handler.device):
                for i in range(SLOTS):
                    handle=data[17+i*64:17+(i+1)*64]
                    self.events.append(self.cuda.Event.from_ipc_handle(self.handler.device,handle))
                    e=self.cuda.Event(enable_timing=False)
                    e.record(self.handler.broadcast_stream)
                    self.done.append(e)
            require(self.send(b"C"+self.session),"commit")
            self.state="ack"
        elif self.state=="commit":
            require(data==b"C"+self.session,"commit")
            require(self.send(b"A"+self.session),"ack")
            self.state="active"
        else:
            require(self.state=="ack" and data==b"A"+self.session,"ack")
            self.state="active"
        self.snapshot()

    def reply(self,n,i,g,tag):
        require(self.send(WIRE.pack(b"A",self.session,n,i,g,tag)),"ack_failed")
        self.count["ack_sent"]+=1

    def parse(self,data):
        require(len(data)==WIRE.size,"size")
        op,sid,n,i,g,tag=WIRE.unpack(data)
        require(sid==self.session and i<SLOTS and n>0 and g>0,"packet")
        return op,n,i,g,tag

    def offer(self,data):
        op,n,i,g,tag=self.parse(data)
        require(op==b"R" and i not in self.pending and self.gen[i]+1==g and
                n<=self.step and n>getattr(self,"last_seen",0),"generation")
        self.gen[i]=g
        self.last_seen=n
        return n,i,g,tag

    def service(self):
        # An ACK for an accepted marker requires proof the PP0 side stream
        # passed its wait. An ignored marker can be ACKed immediately.
        try:
            if not self.rank:
                for i,item in tuple(self.pending.items()):
                    if self.done[i].query():
                        self.reply(*item)
                        del self.pending[i]
                # At execute entry PP0 has not sent H(T). Retire only old
                # timeout notifications, including those followed by no work.
                for _ in range(SLOTS):
                    data=self.recv()
                    if data is None:
                        break
                    item=self.offer(data)
                    require(item[0]<self.step,"early_ready")
                    self.reply(*item)
                    self.count["stale"]+=1
            else:
                for _ in range(SLOTS):
                    data=self.recv()
                    if data is None:
                        break
                    op,n,i,g,tag=self.parse(data)
                    require(op==b"A" and i not in self.released and
                            self.busy.get(i)==(n,i,g,tag),"ack_generation")
                    self.released.add(i)
                    self.count["ack_received"]+=1
                for i in tuple(self.released):
                    if self.events[i].query():
                        self.released.remove(i)
                        del self.busy[i]
        except (OSError,ValueError) as e:
            self.off("service_"+type(e).__name__)

    def enter(self):
        self.enter_ns=time.monotonic_ns()

    def publish(self,stream):
        for _ in range(SLOTS):
            i=self.cursor
            self.cursor=(i+1)%SLOTS
            if i not in self.busy:
                break
        else:
            self.kind="pool_full"
            return
        g=self.gen[i]+1
        self.gen[i]=g
        self.slot,self.generation=i,g
        item=(self.step,i,g,self.tag)
        self.busy[i]=item
        self.events[i].record(stream)
        self.ready_ns=time.monotonic_ns()
        require(self.send(WIRE.pack(b"R",self.session,*item)),"publish")
        self.kind="issued"

    def accept(self,stream):
        deadline=self.enter_ns+BUDGET_NS
        self.kind="timed_out"
        for _ in range(SLOTS+1):
            now=time.monotonic_ns()
            if now>=deadline:
                return
            data=self.recv()
            if data is None:
                left=deadline-time.monotonic_ns()
                if left<=0 or not select.select([self.sock],[],[],left/1e9)[0]:
                    return
                data=self.recv()
                if data is None:
                    return
            item=self.offer(data)
            n,i,g,tag=item
            if n<self.step:
                self.reply(*item)
                self.count["stale"]+=1
                continue
            require(tag==self.tag and n==self.step,"signature")
            self.ready_ns=time.monotonic_ns()
            if self.ready_ns>=deadline:
                self.reply(*item)
                return
            self.slot,self.generation=i,g
            # Once committed, propagate CUDA errors. Never retry a broadcast.
            self.pending[i]=item
            stream.wait_event(self.events[i])
            self.done[i].record(stream)
            self.kind="matched"
            return

    def submit(self,h,b):
        self.act_ns=time.monotonic_ns()
        if self.current is not b or h is not self.handler or self.step!=self.sequence:
            self.off("stale_input")
        if self.state=="off":
            self.kind="disabled"
        elif not self.full:
            self.kind="non_decode"
        else:
            self.streak=(self.streak+1 if self.last==self.step-1 else 1)
            self.last=self.step
            if self.state!="active" or self.prepared<=STARTUP:
                self.kind="startup"
            elif self.streak<3:
                self.kind="streak"
            else:
                require(self.cuda.current_stream(h.device)==h.broadcast_stream,"feedback_stream")
                try:
                    if self.rank:
                        self.publish(h.broadcast_stream)
                    else:
                        self.accept(h.broadcast_stream)
                except (OSError,ValueError) as e:
                    # A transport error before any GPU dependency turns the
                    # side channel off. NCCL always stays on the original path.
                    if self.slot in self.pending:
                        raise
                    self.off("control_"+type(e).__name__)
                    self.kind="disabled"
                self.wait_ns=time.monotonic_ns()-self.act_ns


    def finish(self,kind=None):
        # Called either on the native no-feedback return or after both native
        # broadcasts have been submitted, before returning the slot unchanged.
        end=time.monotonic_ns()
        outcome=kind or self.kind
        self.count[outcome]+=1
        self.count["wait_ns"]+=self.wait_ns
        rec=dict(t=self.step,b=self.enter_ns,e=end,k=outcome,i=self.slot,g=self.generation,
            v=self.tag.hex(),s=self.session.hex(),w=self.wait_ns,r=self.ready_ns,
            a=self.act_ns,p=self.prepared,d=self.state=="off")
        if self.trace:
            rec.update(full=self.full,n=int(getattr(self.current,"num_reqs",0)),
                       physical=int(getattr(self.current,"num_tokens_after_padding",0)),
                       state=self.state,streak=self.streak,reason=self.reason)
        line=(json.dumps(rec,separators=(",",":"))+"\n").encode()
        require(self.out.write(line)==len(line),"truncated log")
        self.current=None
        if self.prepared<=STARTUP or self.prepared%128==0 or self.count[outcome]==1:
            self.snapshot()


def supported(runner,group,dist,torch,version):
    h=runner.pp_handler
    c=runner.vllm_config
    p=c.parallel_config
    if version.split("+")[0]!="0.34.0" or group.world_size!=2 or tuple(group.ranks)!=(0,1):
        return "version_or_group"
    for name,digest in SHA.items():
        path=getattr(sys.modules.get(name),"__file__",None)
        if not path or hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest:
            return "source"
    if (p.tensor_parallel_size!=1 or p.pipeline_parallel_size!=2 or
        p.data_parallel_size!=1 or p.distributed_executor_backend!="mp" or
        not c.scheduler_config.async_scheduling or c.speculative_config is not None or
        runner.pcp_manager is not None or runner.is_pooling_model or h.num_speculative_steps or
        c.model_config.dtype!=torch.bfloat16 or c.model_config.get_hidden_size()!=2048):
        return "model"
    if (list(c.compilation_config.prefill_cudagraph_capture_token_sizes or [])!=GRID or
            os.getenv("MOE_LAYOUT")!="pp2" or os.getenv("MOE_PP_MODE")!="native" or
            os.getenv("B1_PP_TRANSPORT","off") not in ("off","trace")):
        return "grid_or_mode"
    if (dist.get_backend(group.device_group)!="nccl" or dist.get_backend(h.broadcast_group)!="nccl"
        or h.broadcast_group is group.device_group or dist.get_backend(group.cpu_group)!="gloo"
        or h.is_last_rank!=(group.rank_in_group==1) or h.last_rank!=1
        or (not h.is_last_rank and len(h.queue)!=2) or
        torch.device(h.device).type!="cuda" or h.main_stream==h.broadcast_stream or
        torch.cuda.current_stream(h.device)!=h.main_stream):
        return "streams_or_backend"
    return None


def begin(runner):
    h=runner.pp_handler
    if h is None:
        return
    if not hasattr(h,"_b1_ready"):
        import torch
        import torch.distributed as dist
        import vllm
        from vllm.distributed.parallel_state import get_pp_group
        group=get_pp_group()
        reason=supported(runner,group,dist,torch,vllm.__version__)
        store=None
        if not reason:
            try:
                store=dist.distributed_c10d._get_default_store()
            except (RuntimeError,AttributeError):
                reason="no_store"
        h._b1_ready=Lane(group.rank_in_group,store,torch.cuda,h,os.environ["MOE_EVENT_DIR"],
                         trace=os.getenv("B1_PP_READY_TRACE")=="1",reason=reason)
        # Holds IPC owners and imported event objects for the worker lifetime.
        atexit.register(h._b1_ready.snapshot)
    h._b1_ready.start()


def audit(root,start,stop):
    """Strict half-open host window (microseconds). Live, drained services OK.

    One complete pair per non-empty feedback call including native mask skips.
    Violations raise. A disabled control path is visible in issue, never a hit.
    """
    start,stop=int(start)*1000,int(stop)*1000
    require(start<stop,"J bad window")
    data=[]
    for rank in range(2):
        path=Path(root)/"ready"/f"pp-{rank}.jsonl"
        rows={}
        prev=0
        last=0
        session=None
        with path.open("rb") as f:
            for line in f:
                require(line.endswith(b"\n"),"J log partial write")
                x=json.loads(line)
                require(x["t"]>prev and x["e"]>=x["b"]>=last and
                        x["p"]==len(rows)+1,"J sequence")
                prev=x["t"]
                last=x["e"]
                if x["s"]!=ZERO.hex():
                    if session is None:
                        session=x["s"]
                    require(x["s"]==session,"J session change")
                rows[prev]=x
        data.append(rows)
    a,b=data
    require(a.keys()==b.keys(),"J unmatched feedback steps")
    issued=[0]*SLOTS
    count=Counter()
    wait=[]
    extra=Counter()
    pair_types=Counter()
    for t,x in a.items():
        y=b[t]
        lo=min(x["b"],y["b"])
        hi=max(x["e"],y["e"])
        k=x["k"]
        q=y["k"]
        require(x["p"]==y["p"],"J preparation mismatch")
        if q=="issued":
            i=y["i"]
            require(0<=i<SLOTS and y["g"]==issued[i]+1 and
                    y["b"]<=y["a"]<=y["r"]<=y["e"],"J publication order")
            issued[i]+=1
        if k=="matched":
            require(q=="issued" and x["s"]!=ZERO.hex() and x["v"]!=ZERO.hex() and
                    all(x[key]==y[key] for key in ("s","t","i","g","v","p")) and
                    x["p"]>STARTUP and y["r"]<=x["r"] and x["a"]<=x["r"]<=x["e"] and
                    0<=x["r"]-x["b"]<BUDGET_NS,"J unsafe match")
        if hi<start or lo>=stop:
            continue
        if lo<start or hi>=stop:
            count["partial"]+=1
            continue
        count["steps"]+=1
        pair_types[k+"/"+q]+=1
        if k in ("matched","timed_out"):
            count["eligible"]+=1
            count[k]+=1
            wait.append(x["w"])
        if q in ("issued","pool_full"):
            count[q]+=1
        if k=="mask":
            count["mask"]+=1
        if x["d"] or y["d"]:
            extra["disabled"]+=1
        elif (k in ("matched","timed_out") and q in ("issued","pool_full")):
            if x["s"]!=y["s"] or x["v"]!=y["v"]:
                extra["signature"]+=1
        elif k!=q or k not in ("non_decode","mask","startup","streak"):
            extra["gate"]+=1
    result={key:count[key] for key in ("steps","matched","eligible","timed_out","issued",
                                       "pool_full","partial","mask")}
    result.update(issue=sum(extra.values()),issues=dict(extra),pairs=dict(pair_types),
                  host_wait_ms=sum(wait)/1e6,host_max_us=max(wait,default=0)/1e3,
                  host_over_3ms=sum(w>BUDGET_NS for w in wait),budget_us=BUDGET_NS//1000)
    return result
