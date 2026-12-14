"""Loopback-only streaming gateway for the paired MoE experiments."""
import argparse
import asyncio
import hashlib
import json
import math
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import aiohttp
from aiohttp import web


def clock_us():
    return time.monotonic_ns() // 1000


def calibration_chat_event(stream: int, index: int, emitted_us: int) -> bytes:
    """Deterministic SSE framing for a link probe with no model invocation."""
    ident = hashlib.sha256(str(stream).encode()).hexdigest()[:32]
    content = ''.join(chr(0x4e00 + (stream*101 + index*233 + k*941) % 20000) for k in range(2))
    delta = dict(role=None, content=content, reasoning=None, tool_calls=[])
    choice = dict(index=0, delta=delta, logprobs=None, finish_reason=None, stop_reason=None, token_ids=None)
    payload = dict(id='chatcmpl-'+ident, object='chat.completion.chunk', created=1797046800, model='qwen',
                   choices=[choice], usage=None, prompt_token_ids=None, system_fingerprint=None,
                   index=index, emitted_us=emitted_us)
    return b'data: ' + json.dumps(payload, ensure_ascii=False, separators=(',', ':')).encode() + b'\n\n'


@dataclass
class Replica:
    name: str
    port: int
    weight: int
    pending: dict = field(default_factory=dict)
    active: int = 0
    metrics: dict = field(default_factory=dict)
    sample_us: int = 0

    def queue(self):
        return sum(tokens for tokens,_ in self.pending.values())

    def oldest_wait_ms(self):
        return ((clock_us()-min(t for _,t in self.pending.values()))/1000
                if self.pending else 0.0)

    def state(self):
        return dict(name=self.name, pending_prompt=self.queue(), pending_requests=len(self.pending),
                    oldest_pending_ms=self.oldest_wait_ms(),
                    active=self.active, metrics=self.metrics, sample_us=self.sample_us)


METRICS = re.compile(r'^vllm:(num_requests_waiting|num_requests_running|kv_cache_usage_perc|num_preemptions_total)(?:\{[^\n]*?\})?\s+([\d.eE+-]+)(?:\s|$)')


def parse_metrics(body):
    grouped = {}
    for line in body.splitlines():
        match = METRICS.match(line)
        if match:
            grouped.setdefault(match[1], []).append(float(match[2]))
    return {key: (max(values) if key == 'kv_cache_usage_perc' else sum(values))
            for key, values in grouped.items()}


def has_generation(buffer, chunk):
    """Inspect complete SSE data lines until the first visible generated text."""
    buffer.extend(chunk)
    while (end := buffer.find(b'\n')) != -1:
        line = bytes(buffer[:end]).strip()
        del buffer[:end + 1]
        if not line.startswith(b'data:') or line[5:].strip() == b'[DONE]':
            continue
        try:
            data = json.loads(line[5:])
        except ValueError:
            continue
        for choice in data.get('choices', []):
            delta = choice.get('delta', {})
            if any((choice.get('text'), delta.get('content'), delta.get('reasoning'),
                    delta.get('reasoning_content'))):
                return True
    return False


def static_replica(replicas, rid):
    slots = sum(replica.weight for replica in replicas)
    slot = int.from_bytes(hashlib.sha256(rid.encode()).digest()[:8], 'little') % slots
    for replica in replicas:
        if slot < replica.weight:
            return replica
        slot -= replica.weight


def chunk_stage_cost(cfg, rows):
    """Use the next measured shape for unmeasured row counts, including graph transitions."""
    if not rows:
        return [0.0] * len(cfg['prefill_stage_tok_s'])
    for shape in cfg.get('stage_cost_table', []):
        if shape['rows'] >= rows:
            return shape['stage_ms']
    return [rows * 1000 / rate for rate in cfg['prefill_stage_tok_s']]


def choose(replicas, policy, rid, tokens, calibration):
    if len(replicas) == 1 or policy == 'static':
        return static_replica(replicas, rid), {}
    if policy == 'backlog':
        return min(replicas, key=lambda r: (r.queue(), r.active)), {}
    estimates = {}
    components = {}
    for r in replicas:
        cfg = calibration[r.name]
        if clock_us() - r.sample_us > 3_000_000 or 'kv_cache_usage_perc' not in r.metrics:
            continue
        free = cfg['kv_capacity_tokens'] * (1 - r.metrics['kv_cache_usage_perc'])
        waiting = r.queue()
        projected = r.active + len(r.pending) + 1
        step = cfg['decode_base_ms'] + projected * cfg['decode_ms_per_seq']
        # For PP, the slowest stage sets admission throughput. First token
        # crosses both stages and the boundary. All rates are measured on dev.
        stages = cfg['prefill_stage_tok_s']
        queue_ms = waiting * cfg.get('pending_ms_per_token',1000/min(stages))
        prefill_ms = tokens * cfg.get('admission_ms_per_token',sum(1000/s for s in stages))
        # Protect long-waiting admissions by accounting for an already observed
        # queue stall when the development token-rate estimate is optimistic.
        queue_delay = max(queue_ms, r.oldest_wait_ms())
        ttft = (cfg.get('ttft_intercept_ms',step) + cfg.get('active_ttft_ms',0)*r.active
                + queue_delay + prefill_ms)
        chunk = cfg['chunk_tokens']
        full, tail = divmod(tokens, chunk)
        full_cost = chunk_stage_cost(cfg, chunk)
        tail_cost = chunk_stage_cost(cfg, tail)
        prompt_stages = [full * cost + tail_ms for cost, tail_ms in zip(full_cost, tail_cost)]
        exposed = max(full_cost if full else tail_cost)
        reserved = projected * cfg['kv_reserve_tokens']
        estimates[r.name] = [int(waiting + tokens + reserved > free),
                             r.active * max(0, step + exposed - cfg['itl_slo_ms']),
                             ttft]
        components[r.name] = dict(estimated_free_kv_tokens=free, reserved_decode_tokens=reserved,
                                  prefill_stage_ms=prompt_stages, exposed_chunk_stage_ms=exposed,
                                  queue_delay_ms=queue_delay, decode_step_ms=step,
                                  estimated_first_ms=ttft)
    if len(estimates) < len(replicas):
        r, _ = choose(replicas, 'backlog', rid, tokens, calibration)
        return r, {'fallback': 'incomplete_or_stale_metrics', 'estimates': estimates,
                   'estimate_components': components}
    if policy == 'guarded-backlog':
        first_limit_ms = 2000 if tokens <= 2048 else 8000
        eligible = [r for r in replicas if estimates[r.name][0] == 0 and
                    estimates[r.name][1] == 0 and estimates[r.name][2] <= first_limit_ms]
        if eligible:
            return min(eligible, key=lambda r: (r.queue(), r.active)), {
                'estimates': estimates, 'estimate_components': components,
                'eligible_replicas': [r.name for r in eligible], 'guard_decision': 'backlog_among_eligible'}
        return min(replicas, key=lambda r: estimates[r.name]), {
            'estimates': estimates, 'estimate_components': components,
            'eligible_replicas': [], 'guard_decision': 'all_predicted_at_risk'}
    return min(replicas, key=lambda r: estimates[r.name]), {'estimates': estimates,
                                                           'estimate_components': components}


class DiagnosticArrivals:
    """Stage one WSL trace, then admit on a single server clock in manifest order."""

    def __init__(self, plan):
        self.plan = plan
        self.received = set()
        self.ready = {rid: asyncio.Event() for rid in plan}
        self.successor = dict(zip(plan, list(plan)[1:]))
        offsets = [entry['offset_us'] for entry in plan.values()]
        if not offsets or min(offsets) < 0 or offsets != sorted(offsets):
            raise ValueError('diagnostic arrivals must be ordered')

    async def stage(self, rid, tokens, body):
        received = clock_us()
        item = self.plan.get(rid)
        if (rid in self.received or not item or item['tokens'] != tokens
                or item['sha256'] != hashlib.sha256(body).hexdigest()):
            raise web.HTTPBadRequest(text='request differs from the diagnostic plan')
        self.received.add(rid)
        if len(self.received) == len(self.plan):
            self.origin = clock_us() + 2_000_000
            self.ready[next(iter(self.plan))].set()
        await asyncio.wait_for(self.ready[rid].wait(), timeout=120)
        target = self.origin + item['offset_us']
        while (remaining := target - clock_us()) > 0:
            await asyncio.sleep(remaining / 1e6)
        if rid in self.successor:
            self.ready[self.successor[rid]].set()
        return dict(staged_us=received, target_us=target)


def make_app(args):
    replicas = [Replica(name, int(port), int(weight)) for name, port, weight in
                (s.split(',') for s in args.replica)]
    assert all(0 < r.port <= 65535 and r.weight > 0 for r in replicas)
    assert len(set(r.name for r in replicas)) == len(replicas)
    calibration = json.loads(args.calibration.read_text()) if args.calibration else {}
    if args.policy in ('deadline', 'guarded-backlog'):
        for r in replicas:
            cfg = calibration[r.name]
            values = [cfg[k] for k in ('kv_capacity_tokens', 'decode_base_ms',
                      'decode_ms_per_seq', 'chunk_tokens', 'kv_reserve_tokens', 'itl_slo_ms')]
            if (not cfg['prefill_stage_tok_s'] or
                not isinstance(cfg['chunk_tokens'],int) or cfg['chunk_tokens'] <= 0 or
                any(not math.isfinite(x) or x < 0 for x in values) or
                any(not math.isfinite(x) or x <= 0 for x in cfg['prefill_stage_tok_s'])):
                raise ValueError('invalid development calibration')
    plan = getattr(args, 'diagnostic_arrivals', None)
    arrivals = DiagnosticArrivals(plan) if plan is not None else None
    app = web.Application(client_max_size=8 * 1024**2)

    guard = getattr(args, "guard", None)

    def event(kind, **fields):
        if guard is not None:
            guard.observe(kind, clock_us(), fields)
        print(json.dumps(dict(event=kind, server_us=clock_us(), **fields)), file=app['log'], flush=True)

    async def scrape(r):
        try:
            async with app['http'].get(f'http://127.0.0.1:{r.port}/metrics', timeout=1.5) as resp:
                resp.raise_for_status()
                r.metrics = parse_metrics(await resp.text())
                r.sample_us = clock_us()
        except (aiohttp.ClientError, asyncio.TimeoutError):
            pass

    async def monitor():
        while True:
            await asyncio.gather(*(scrape(r) for r in replicas))
            event('sample', replicas=[r.state() for r in replicas])
            await asyncio.sleep(1)

    async def lifetime(_):
        args.log.parent.mkdir(parents=True, exist_ok=True)
        with args.log.open('x', encoding='utf8') as app['log']:
            async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0),
                    timeout=aiohttp.ClientTimeout(total=None, sock_connect=10)) as app['http']:
                task = asyncio.create_task(monitor())
                yield
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def state(_):
        info = dict(server_us=clock_us(), policy=args.policy, replicas=[r.state() for r in replicas])
        if arrivals is not None:
            info['diagnostic_arrivals'] = len(plan)
        return web.json_response(info)

    async def transport_probe(req):
        # Reuse the experiment's tunnel for a known-cadence stream without model work.
        chat = req.query.get('profile') == 'chat400'
        if chat:
            try:
                number = int(req.query.get('stream', ''))
            except ValueError:
                raise web.HTTPBadRequest(text='invalid calibration stream')
            if not 0 <= number < 64:
                raise web.HTTPBadRequest(text='invalid calibration stream')
        stream = web.StreamResponse(headers={"Content-Type":"text/event-stream"})
        await stream.prepare(req)
        target = asyncio.get_running_loop().time()
        for index in range(100):
            target += 0.025
            await asyncio.sleep(max(0, target - asyncio.get_running_loop().time()))
            if chat:
                await stream.write(calibration_chat_event(number, index, clock_us()))
            else:
                data = json.dumps(dict(index=index, emitted_us=clock_us()))
                await stream.write(("data: " + data + "\n\n").encode())
        await stream.write_eof()
        return stream

    async def proxy(req):
        generating = req.method == 'POST'
        body = await req.read()
        rid = req.headers.get('X-Request-Id') or uuid.uuid4().hex
        try:
            tokens = int(req.headers.get('X-Prompt-Tokens', '0'))
        except ValueError:
            raise web.HTTPBadRequest(text='invalid X-Prompt-Tokens')
        if generating and (tokens < 0 or (len(replicas) > 1 and tokens == 0)):
            raise web.HTTPBadRequest(text='positive input token count required for routing')
        timing = await arrivals.stage(rid, tokens, body) if generating and arrivals is not None else {}
        if generating and guard is not None:
            baseline, _ = choose(replicas, 'backlog', rid, tokens, calibration)
            replica, reason = guard.choose(replicas, rid, tokens, body, baseline, clock_us)
        else:
            replica, reason = choose(replicas, args.policy, rid, tokens, calibration) if generating else (replicas[0], {})
        ticket = uuid.uuid4().hex
        active = False
        prepared = False
        status = None
        delivery = {}
        if generating:
            event('route', request_id=rid, input_tokens=tokens, replica=replica.name,
                  snapshot=[r.state() for r in replicas], **reason, **timing)
            replica.pending[ticket] = (tokens,clock_us())
        try:
            async with app['http'].request(req.method, f'http://127.0.0.1:{replica.port}{req.path}',
                    data=body or None, headers={'Content-Type':'application/json', 'X-Request-Id':rid}) as upstream:
                status = upstream.status
                downstream = web.StreamResponse(status=status, headers={
                    'Content-Type':upstream.headers.get('Content-Type', 'application/octet-stream'),
                    'X-Request-Id':rid})
                trace = generating and upstream.content_type == 'text/event-stream' and status == 200
                if trace:
                    # Each write can contain part of an SSE event, or several events.
                    # Buffer byte ends and timestamps only. Flush with the existing end record.
                    downstream.headers['X-Stream-Id'] = ticket
                    writes = []
                    body_bytes = 0
                    delivery = dict(stream_id=ticket, writes=writes)
                await downstream.prepare(req)
                prepared = True
                prefix = bytearray()
                async for chunk in upstream.content.iter_any():
                    if generating and not active and status < 400 and has_generation(prefix, chunk):
                        # Proxy-visible progress is only used to estimate load.
                        replica.pending.pop(ticket)
                        replica.active += 1
                        active = True
                        event('first_content', request_id=rid, replica=replica.name)
                    if trace:
                        body_bytes += len(chunk)
                        writes.append((body_bytes, clock_us()))
                    await downstream.write(chunk)
                await downstream.write_eof()
                return downstream
        except (OSError, aiohttp.ClientError, asyncio.TimeoutError) as exc:
            event('transport_error', request_id=rid, error=repr(exc))
            if prepared:
                if req.transport:
                    req.transport.close()
                raise
            raise web.HTTPBadGateway(text='upstream connection failed') from exc
        finally:
            if generating:
                replica.pending.pop(ticket, None)
                replica.active -= int(active)
                event('end', request_id=rid, upstream_status=status, replica=replica.name, **delivery)

    app.cleanup_ctx.append(lifetime)
    app.router.add_get('/state', state)
    app.router.add_get('/calibration/transport', transport_probe)
    app.router.add_get('/v1/models', proxy)
    app.router.add_post('/v1/chat/completions', proxy)
    app.router.add_post('/v1/completions', proxy)
    return app


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replica', action='append', required=True, metavar='NAME,PORT,WEIGHT')
    p.add_argument('--policy', choices=['static', 'backlog', 'deadline', 'guarded-backlog'], default='static')
    p.add_argument('--calibration', type=Path)
    p.add_argument('--diagnostic-arrivals', type=json.loads, help='one pre-staged WSL diagnostic trace')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--log', type=Path, required=True)
    args = p.parse_args()
    web.run_app(make_app(args), host='127.0.0.1', port=args.port, access_log=None,
                handler_cancellation=True)
