"""Causal B1 routing. No file access or model calls in the decision path."""
import hashlib
import json
import math
import random
import time
from bisect import bisect_right
from collections import Counter, defaultdict

NAMES = ("main", "aux")
FRESH_US = 3_000_000
REFILL_US = 1_000_000
SEED = 20261214
WIDTHS = (4, 8, 16, 64)


def pct(values, q=.95):
    xs = sorted(values)
    return xs[max(0, math.ceil(q * len(xs))-1)] if xs else None


def conflict(pair):
    m, a = pair
    return (m["pending_requests"] == 1 and a["pending_requests"] == 0
            and a["active"] > m["active"] and 127 <= m["pending_prompt"] <= 128)


def key(pair, width):
    m, a = pair
    return "%s:%s:%s:%s" % (width, m["active"] // width, a["active"] // width,
                             int(m["oldest_pending_ms"] // 50))


def health(pair, now):
    for s in pair:
        if not 0 <= now-s["sample_us"] <= FRESH_US or not s["sample_us"]:
            return "stale"
        x = s["metrics"]
        for k in ("num_requests_waiting", "kv_cache_usage_perc", "num_preemptions_total"):
            if not math.isfinite(x.get(k, math.nan)) or x[k] < 0:
                return "metrics"
        if x["num_preemptions_total"]:
            return "preemption"
        if x["num_requests_waiting"]:
            return "waiting"
        if x["kv_cache_usage_perc"] >= .85:
            return "kv"
    return ""


class Guard:
    def __init__(self, mode, table=None, mapping=None):
        if mode not in ("probe", "shadow", "active", "fixed"):
            raise ValueError(mode)
        self.mode, self.table, self.mapping = mode, table or {}, mapping or {}
        self.rng = random.Random(SEED)
        self.next_us = self.pause_until = 0
        self.healthy_since = None
        self.sent = {}
        self.config_id = hashlib.sha256(json.dumps([mode, table, mapping],
            sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]

    def pause(self, now):
        self.pause_until = now + 2_000_000
        self.healthy_since = None

    def observe(self, kind, now, fields):
        rid = fields.get("request_id")
        if kind == "transport_error" or (kind == "end" and fields.get("upstream_status") != 200):
            self.pause(now)
        if kind in ("first_content", "end") and rid in self.sent:
            at, limit = self.sent.pop(rid)
            if kind == "end" or now-at > limit:
                self.pause(now)

    def decide(self, pair, base, rid, tokens, eligible, now):
        rec = dict(mode=self.mode, base=base, proposed=base, reason="backlog",
                   config=self.config_id, prob_main=None)
        if self.mode == "fixed":
            if self.mapping.get(rid) not in NAMES or not eligible:
                raise ValueError("request outside the frozen assignment")
            rec.update(reason="fixed", proposed=self.mapping[rid])
            return self.mapping[rid], rec
        if tokens not in (127, 128) or not eligible:
            rec.update(reason="uncovered_length")
            return base, rec
        bad = health(pair, now)
        if bad or pair[0]["pending_requests"] > 1 or pair[0]["oldest_pending_ms"] > 250:
            self.pause(now)
            rec.update(reason=bad or "backpressure")
            return base, rec
        if self.healthy_since is None:
            self.healthy_since = now
        if base != "aux" or not conflict(pair):
            return base, rec
        if now < self.pause_until or now-self.healthy_since < 1_000_000:
            rec.update(reason="recover")
        elif now < self.next_us or self.sent:
            rec.update(reason="budget")
        elif self.mode == "probe":
            rec.update(prob_main=.25, reason="randomized",
                       proposed="main" if self.rng.random() < .25 else base)
        else:
            cells = self.table.get("cells", {})
            cell = next((k for k in (key(pair,w) for w in WIDTHS) if k in cells and
                         all(lo<=s["active"]<=hi for s,(lo,hi) in zip(pair,cells[k]["support"]))),None)
            if cell is None:
                rec.update(reason="unsupported")
            else:
                stats = cells[cell]
                rec.update(cell=cell, estimate=stats, reason=stats["reason"])
                if stats["reason"] == "supported":
                    rec.update(proposed="main")
        if rec["proposed"] != base:
            self.next_us = now + REFILL_US
            if self.mode != "shadow":
                self.sent[rid] = (now, rec.get("estimate", {}).get("first_guard_us", 250_000))
        return (base if self.mode == "shadow" else rec["proposed"]), rec

    def choose(self, replicas, rid, tokens, body, base, clock):
        start = clock()
        req = json.loads(body)
        eligible = (req.get("max_tokens") == 256 and req.get("ignore_eos") is True
                    and req.get("stream") is True and req.get("model") == "qwen")
        pair = [r.state() for r in replicas]
        if tuple(r["name"] for r in pair) != NAMES:
            raise ValueError("unrecognized replicas")
        group, decision = self.decide(pair, base.name, rid, tokens, eligible, start)
        decision.update(actual=group, overhead_us=clock()-start)
        return replicas[NAMES.index(group)], {"guard": decision}


def rows(path):
    with path.open(encoding="utf8") as fp:
        yield from map(json.loads, fp)


def labels(folder):
    """Development only. Same raw clock for all client streams. Never used online."""
    routes = {x["request_id"]: x for x in rows(folder/"gateway/routes.jsonl")
              if x["event"] == "route"}
    clients = {x["request_id"]: x for x in rows(folder/"window/replay/client.jsonl")}
    if routes.keys() != clients.keys() or any(c["status"] != "success" for c in clients.values()):
        raise ValueError("incomplete development window")
    # For each admission examine the gap straddling it or the next completed
    # gap of already decoding EP6 streams. Match by pre-admission state.
    streams = {k: [chunk["at_us"] for chunk in c["chunks"]]
               for k,c in clients.items() if routes[k]["replica"] == "main"}
    origin = min(c["scheduled_us"] for c in clients.values())
    for rid, r in routes.items():
        c = clients[rid]
        at = c["send_us"]
        t = (c["scheduled_us"]-origin)/1e6
        if t < 20 or r.get("guard", {}).get("prob_main") != .25:
            continue
        gaps = []
        for ts in streams.values():
            i = bisect_right(ts, at)
            if 0 < i < len(ts):
                gaps.append(max(b-a for a,b in zip(ts[i-1:i+1],ts[i:i+2])))
        if gaps:
            yield dict(at=t, group=r["replica"], pair=r["snapshot"],
                       elapsed=c["end_us"]-at, first=c["chunks"][0]["at_us"]-at,
                       gap=pct(gaps), decode=c["end_us"]-c["chunks"][0]["at_us"])


def fit(samples, identity, *, extended=False):
    # Prespecified before R2. Exclude t<20 in labels(). At least twenty
    # observations per arm in each block so nearest-rank P95 is not max.
    split, n_train, n_val = (180,20,20) if extended else (70,8,4)
    bins = defaultdict(lambda: defaultdict(list))
    for s in samples:
        for w in WIDTHS:
            bins[key(s["pair"], w)][s["group"], s["at"] >= split].append(s)
    cells = {}
    for k, groups in bins.items():
        # Pilot only. Never claim statistical significance from a short probe.
        if any(len(groups[name,held]) < (n_val if held else n_train) for name in NAMES for held in (0,1)):
            continue
        def block(held):
            return {g: {"n": len(groups[g,held]), **{
                m:pct([s[m] for s in groups[g,held]]) for m in ("first","elapsed","decode","gap")}}
                    for g in NAMES}
        train, val = block(False), block(True)
        margin = sum(abs(train[g]["elapsed"]-val[g]["elapsed"]) for g in NAMES)
        gains = [b["aux"]["elapsed"]-b["main"]["elapsed"] for b in (train,val)]
        reason = "supported"
        if min(gains) <= margin:
            reason = "uncertain"
        elif any(b["main"]["first"] > 250_000 for b in (train,val)):
            reason = "first_risk"
        elif any(b["main"]["gap"] > b["aux"]["gap"]*1.10 for b in (train,val)):
            reason = "existing_stream_risk"
        # Reject extrapolation, including a cold-start state falling into the coarsest bin.
        support = []
        for j in range(2):
            levels = [[s["pair"][j]["active"] for held in (False,True) for s in groups[g,held]]
                      for g in NAMES]
            support.append([max(map(min,levels)), min(map(max,levels))])
        if any(lo>hi for lo,hi in support):
            reason="no_overlap"
        cells[k] = dict(train=train, validation=val, support=support, drift_us=margin, reason=reason,
                        first_guard_us=min(250000, round(1.15*max(b["main"]["first"] for b in (train,val)))))
    return dict(identity=identity, schema=2, seed=SEED, cells=cells,
                split_s=split, min_train=n_train, min_val=n_val,
                usable=sum(c["reason"] == "supported" for c in cells.values()))
