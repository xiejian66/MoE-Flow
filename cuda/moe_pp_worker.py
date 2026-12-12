"""Select with --worker-cls moe_pp_worker.BoundaryWorker on the PP2 service."""
import json
import os
import time
from contextlib import ExitStack, nullcontext
from pathlib import Path

import torch
from vllm.distributed import get_pp_group, get_tp_group
from vllm.v1.worker.gpu_worker import Worker

from pp_codec import Codec, MAP_ROWS, MODES, WIDTH, packet_layout, row_maps, row_runs, wire_bytes
from select_wire import shape_key


class BoundaryWorker(Worker):
    def compile_or_warm_up_model(self, *args, **kwargs):
        result = super().compile_or_warm_up_model(*args, **kwargs)
        if getattr(self,"_boundary_hooks_installed",False):
            return result
        self._boundary_hooks_installed=True
        group = get_pp_group()
        self.install_pp_codec(group, get_tp_group())
        stage_dir = os.environ.get("MOE_PP_STAGE_DIR")
        if stage_dir:
            from stage_events import install
            install(self, group, stage_dir)
        return result

    def install_pp_codec(self, group, tp_group):
        if group.world_size != 2 or tp_group.world_size != 1:
            raise ValueError("boundary worker requires TP1 PP2")
        mode = os.environ.get("MOE_PP_MODE", "native")
        if mode not in (*MODES, "C4"):
            raise ValueError(f"unknown MOE_PP_MODE {mode}")
        policy = None
        if mode == "C4":
            policy = json.loads(Path(os.environ["MOE_PP_POLICY"]).read_bytes())
            approved = set(policy["quality_runs"])
            if (policy["version"] != 1 or not approved <= set(MODES)
                    or policy["backend"] != os.environ.get("MOE_PP_BACKEND","segments")
                    or policy["default"] not in approved or not set(policy["choices"].values()) <= approved):
                raise ValueError("invalid boundary policy")
        codec = Codec() if mode != "native" else None
        trace_dir = os.environ.get("MOE_PP_TRACE_DIR")
        trace = None
        if trace_dir and group.is_first_rank:
            Path(trace_dir).mkdir(parents=True, exist_ok=True)
            trace = (Path(trace_dir) / f"pp-{group.rank_in_group}-{os.getpid()}.jsonl").open("x", buffering=1)
        send, recv = group.isend_tensor_dict, group.irecv_tensor_dict
        step = 0
        sample_dir = os.environ.get("MOE_PP_SAMPLE_DIR")
        sample_limit = int(os.environ.get("MOE_PP_SAMPLES_PER_PHASE", "1"))
        saved_shapes = set()
        profile = bool(trace_dir) and os.environ.get("MOE_PROFILE") == "1"
        if mode == "native" and not trace_dir and not sample_dir:
            return

        def mark(label):
            if not trace_dir:
                return nullcontext()
            if not profile:
                return torch.cuda.nvtx.range(label)
            contexts = ExitStack()
            contexts.enter_context(torch.cuda.nvtx.range(label))
            contexts.enter_context(torch.profiler.record_function(label))
            return contexts

        def batch_record(batch):
            return dict(request_ids=batch.req_ids, scheduled_rows=batch.num_scheduled_tokens.tolist(),
                        logical_rows=int(batch.num_tokens),
                        query_offsets=batch.query_start_loc_np[:batch.num_reqs + 1].tolist(),
                        prefill_len=batch.prefill_len_np.tolist(),
                        prefill_done=batch.num_computed_prefill_tokens_np.tolist())

        def encode(tensors, *args, **kwargs):
            nonlocal step
            step += 1
            h, r = tensors.get("hidden_states"), tensors.get("residual")
            row_count = int(h.shape[0]) if isinstance(h, torch.Tensor) and h.ndim else 0
            batch = getattr(getattr(self.model_runner, "execute_model_state", None), "input_batch", None)
            selected = mode
            reason = None
            runs = []
            map_begin = time.monotonic_ns() if trace is not None else None
            if set(tensors) != {"hidden_states", "residual"} or not Codec.compatible(h, r):
                reason = "incompatible_tensors"
            elif mode in ("C1", "C4") or trace is not None or sample_dir:
                if batch is None:
                    reason = "missing_batch"
                else:
                    try:
                        runs = row_runs(batch, row_count)
                    except ValueError as error:
                        reason = str(error)
            selected_key = None
            if mode == "C4" and reason is None:
                selected_key = shape_key(runs)
                selected = policy["choices"].get(selected_key, policy["default"])
            if reason and (mode in ("C1", "C4") or reason == "incompatible_tensors"):
                selected = "native"
            map_us = (time.monotonic_ns()-map_begin)/1000 if map_begin is not None else None
            warmup = (bool(sample_dir or trace is not None) and batch is not None and bool(batch.req_ids)
                      and all(rid.startswith("_warmup_") for rid in batch.req_ids))
            if sample_dir and reason is None and runs and not warmup:
                prefill = sum(count for count, flag in runs if flag)
                live_decode = batch.num_tokens - prefill
                shape = ("mixed" if prefill and live_decode else
                         "prefill" if prefill else "decode")
                case = (shape, shape_key(runs))
                if case not in saved_shapes and sum(key[0] == shape for key in saved_shapes) < sample_limit:
                    path = Path(sample_dir)
                    path.mkdir(parents=True, exist_ok=True)
                    with (path / f"step-{step}-{shape}.pt").open("xb") as out:
                        torch.save(dict(hidden=h.cpu(), residual=r.cpu(), runs=runs, **batch_record(batch)), out)
                    saved_shapes.add(case)
            packet = tensors
            segments = []
            pack_us = None
            layout_us = None
            if selected != "native":
                layout_begin = time.monotonic_ns() if trace is not None else None
                segments = packet_layout(selected, row_count, runs)
                nbytes = wire_bytes(segments)
                wire = torch.empty(nbytes, device=h.device, dtype=torch.uint8)
                if layout_begin is not None:
                    layout_us = (time.monotonic_ns()-layout_begin)/1000
                with mark(f"pp.pack/{selected}/{row_count}/{step}"):
                    before = time.monotonic_ns() if trace is not None else None
                    codec.launch(h, r, wire, segments, split=selected == "C2")
                    if before is not None:
                        pack_us = (time.monotonic_ns()-before)/1000
                packet = {"moe_pp_segments_v1": segments, "moe_pp_wire": wire}
            with mark(f"pp.send/{selected}/{row_count}/{step}"):
                send_begin = time.monotonic_ns() if trace is not None else None
                handles = send(packet, *args, **kwargs)
                send_us = (time.monotonic_ns()-send_begin)/1000 if send_begin is not None else None
            if trace is not None:
                nbytes = sum(t.numel() * t.element_size() for t in packet.values()
                             if isinstance(t, torch.Tensor) and t.is_cuda)
                metadata = getattr(handles[0], "_retained", None) if handles else None
                data = dict(step=step, monotonic_us=time.monotonic_ns() // 1000, mode=mode, used=selected,
                            reason=reason, warmup=warmup, rows=row_count, row_runs=runs, segments=segments,
                            policy_key=selected_key, policy_hit=bool(policy and selected_key in policy["choices"]),
                            wire_payload_bytes=nbytes, device_packets=sum(isinstance(t, torch.Tensor)
                            and t.is_cuda and t.numel() > 0 for t in packet.values()))
                if metadata is not None:
                    data.update(cpu_metadata_messages=len(metadata),
                                cpu_metadata_payload_bytes=sum(t.numel()*t.element_size() for t in metadata))
                data["backend"] = codec.backend if codec and selected != "native" else "native"
                data["host_row_classification_us"] = map_us
                data["host_layout_and_wire_alloc_us"] = layout_us
                data["host_pack_submit_us"] = pack_us
                data["host_dict_send_submit_us"] = send_us
                if data["backend"] == "bitmap":
                    launches = (row_count+MAP_ROWS-1)//MAP_ROWS * (2 if selected == "C2" else 1)
                    data.update(sender_map_parameter_bytes=768*launches,
                                sender_map_cache=dict(row_maps.cache_info()._asdict()))
                if batch is not None:
                    data.update(batch_record(batch))
                trace.write(json.dumps(data) + "\n")
            return handles

        received_step = 0
        recv_log = None
        if trace_dir and group.is_last_rank:
            Path(trace_dir).mkdir(parents=True, exist_ok=True)
            recv_log = (Path(trace_dir) / f"recv-1-{os.getpid()}.jsonl").open("x", buffering=1)

        def decode(*args, **kwargs):
            nonlocal received_step
            received_step += 1
            ordinal = received_step
            with mark(f"pp.recv/{mode}/{ordinal}"):
                begin = time.monotonic_ns() if recv_log is not None else None
                tensors, handles, postprocess = recv(*args, **kwargs)
                recv_us = (time.monotonic_ns()-begin)/1000 if begin is not None else None
            if tensors is None or "moe_pp_wire" not in tensors:
                return tensors, handles, postprocess
            if codec is None:
                raise RuntimeError("PP ranks have incompatible codec settings")
            wire = tensors["moe_pp_wire"]
            segments = tensors["moe_pp_segments_v1"]
            layout_begin = time.monotonic_ns() if recv_log is not None else None
            rows = sum(raw + quant for raw, quant in segments)
            h = torch.empty((rows, WIDTH), dtype=torch.bfloat16, device=wire.device)
            r = torch.empty_like(h)
            layout_us = (time.monotonic_ns()-layout_begin)/1000 if layout_begin is not None else None

            def after_receive():
                with mark(f"pp.unpack/{mode}/{rows}/{ordinal}"):
                    before = time.monotonic_ns() if recv_log is not None else None
                    codec.launch(h, r, wire, segments, unpack=True)
                    submit_us = (time.monotonic_ns()-before)/1000 if before is not None else None
                wire.record_stream(torch.cuda.current_stream(wire.device))
                if recv_log is not None:
                    rec = dict(receiver_call=ordinal, mode=mode, backend=codec.backend, rows=rows,
                               wire_payload_bytes=wire.numel(), host_dict_recv_submit_us=recv_us,
                               host_layout_and_alloc_us=layout_us, host_unpack_submit_us=submit_us)
                    if codec.backend == "bitmap":
                        rec.update(receiver_map_parameter_bytes=768*((rows+MAP_ROWS-1)//MAP_ROWS),
                                   receiver_map_cache=dict(row_maps.cache_info()._asdict()))
                    recv_log.write(json.dumps(rec)+"\n")

            return {"hidden_states": h, "residual": r}, handles, [*postprocess, after_receive]

        if group.is_first_rank:
            group.isend_tensor_dict = encode
        if group.is_last_rank:
            group.irecv_tensor_dict = decode
            handler = getattr(self.model_runner, "pp_handler", None)
            if trace_dir and handler is not None:
                Path(trace_dir).mkdir(parents=True, exist_ok=True)
                path = Path(trace_dir) / f"return-1-{os.getpid()}.jsonl"
                return_log = path.open("x", buffering=1)
                broadcast = handler.broadcast

                def broadcast_samples(sampled_token_ids, num_sampled, num_rejected, input_batch):
                    before = time.monotonic_ns()
                    with mark(f"pp.return/{input_batch.num_reqs}"):
                        result = broadcast(sampled_token_ids, num_sampled, num_rejected, input_batch)
                    after = time.monotonic_ns()
                    sent = handler.sampled_tokens_broadcast
                    sample_bytes = sampled_token_ids.numel() * sampled_token_ids.element_size()
                    count_bytes = sum(t.numel()*t.element_size() for t in (num_sampled, num_rejected))
                    event = dict(request_ids=input_batch.req_ids, monotonic_us=before//1000,
                                 host_submit_us=(after-before)/1000, device_packets=2 if sent else 0,
                                 sample_bytes=sample_bytes if sent else 0, combined_count_bytes=count_bytes if sent else 0,
                                 stream=handler.broadcast_stream.cuda_stream)
                    return_log.write(json.dumps(event) + "\n")
                    return result

                handler.broadcast = broadcast_samples
