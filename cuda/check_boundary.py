"""Verify the byte contract, arbitrary row order, same-stream reuse and graph replay."""
import argparse
import json
from types import SimpleNamespace

import torch

from pp_codec import Codec, MODES, WIDTH, packet_layout, row_runs, wire_bytes


def reference(h, r, mask):
    payload = []
    recovered = h.clone()
    for i, compress in enumerate(mask):
        payload.append(r[i].view(torch.uint8))
        if not compress:
            payload.append(h[i].view(torch.uint8))
            continue
        values = h[i].float().view(-1, 128)
        scale = (values.abs().amax(dim=1) / 127).bfloat16()
        scale = torch.where(scale == 0, 1, scale)
        q = (values / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
        payload.extend((q.flatten().view(torch.uint8), scale.view(torch.uint8)))
        recovered[i] = (q.float() * scale[:, None]).flatten().bfloat16()
    wire = torch.cat(payload) if payload else torch.empty(0, dtype=torch.uint8, device=h.device)
    return wire, recovered


def check():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lib", required=True)
    parser.add_argument("--seed", type=int, default=1347)
    args = parser.parse_args()
    codec = Codec(args.lib)
    torch.manual_seed(args.seed)
    store = torch.empty(8 * 8192, dtype=torch.uint8, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    probes = [
        # query boundaries, prefill lengths, already-computed lengths, wire row count
        ([0], [], [], 0), ([0, 1], [2], [2], 1), ([0, 1], [1], [0], 1),
        ([0, 2, 3, 5, 6], [2, 1, 4, 1], [0, 1, 2, 1], 8),
        ([0, 1, 3, 4, 6], [1, 3, 2, 2], [1, 2, 2, 0], 6)
    ]
    expected_flags = [[], [False], [True],
                      [True, True, False, True, True, False, False, False],
                      [False, True, False, False, True, True]]
    with torch.cuda.stream(stream):
        for probe_index, ((offsets, lengths, computed, rows), flags) in enumerate(zip(probes, expected_flags)):
            sizes = [y - x for x, y in zip(offsets, offsets[1:])]
            batch = SimpleNamespace(num_draft_tokens=0, pcp=None, num_admitted_draft_tokens=None,
                                    num_reqs=len(sizes), num_tokens=offsets[-1], num_tokens_after_padding=rows,
                                    query_start_loc_np=offsets, num_scheduled_tokens=sizes,
                                    prefill_len_np=lengths, num_computed_prefill_tokens_np=computed)
            runs = row_runs(batch, rows)
            assert [flag for n, flag in runs for _ in range(n)] == flags
            h = torch.randn((rows, WIDTH), dtype=torch.bfloat16, device="cuda")
            r = torch.randn_like(h)
            h[:, :128] = 0
            h[:, 128] = 90
            h[:, 256:384] *= 1.e-25
            separate_wire = None
            for mode in MODES[1:]:
                segments = packet_layout(mode, rows, runs)
                wire = store[:wire_bytes(segments)]
                output, residual = torch.empty_like(h), torch.empty_like(r)
                mask = flags if mode == "C1" else [mode != "C0"] * rows
                def launch():
                    codec.launch(h, r, wire, segments, split=mode == "C2")
                    codec.launch(output, residual, wire, segments, unpack=True)
                expected_wire, expected_h = reference(h, r, mask)
                launch()
                assert torch.equal(expected_wire, wire) and torch.equal(output, expected_h)
                assert torch.equal(residual.view(torch.uint8), r.view(torch.uint8))
                if mode == "C2":
                    separate_wire = wire.clone()
                if mode == "C3":
                    assert torch.equal(wire, separate_wire)
                if rows:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        launch()
                    # Replay into poisoned outputs with different input contents.
                    h.neg_()
                    output.fill_(9)
                    residual.fill_(9)
                    wire.fill_(233)
                    graph.replay()
                    expected_wire, expected_h = reference(h, r, mask)
                    assert torch.equal(wire, expected_wire) and torch.equal(output, expected_h)
                    assert torch.equal(residual.view(torch.uint8), r.view(torch.uint8))
                    h.neg_()
                print(json.dumps(dict(probe=probe_index, mode=mode, rows=rows, segments=segments,
                                      wire_bytes=wire.numel(), bitwise_reference=True, graph_replay=bool(rows))))
        stream.synchronize()
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), sm=torch.cuda.get_device_capability(),
                          torch=torch.__version__, seed=args.seed)))


if __name__ == "__main__":
    check()
