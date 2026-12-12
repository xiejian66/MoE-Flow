"""Account for Qwen's actual checkpoint tensors and their EP/PP storage."""
import argparse
from collections import Counter
import json
from math import prod
from pathlib import Path
import re
import struct


def tensor_headers(directory):
    index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    entries = {}
    for shard in sorted(set(index.values())):
        with (directory / shard).open("rb") as file:
            size, = struct.unpack("<Q", file.read(8))
            header = json.loads(file.read(size))
        header.pop("__metadata__", None)
        for name, item in header.items():
            if name in entries or index[name] != shard:
                raise ValueError(f"index disagrees with header for {name}")
            entries[name] = item
    if set(entries) != set(index):
        raise ValueError("incomplete checkpoint headers")
    return entries


def account(source, target, layout_dirs):
    cfg = json.loads((source / "config.json").read_text())
    layers, experts, selected = (cfg[key] for key in
        ("num_hidden_layers", "num_experts", "num_experts_per_tok"))
    full, quant = tensor_headers(source), tensor_headers(target)
    source_params = Counter()
    stored = Counter()
    expert_bytes = Counter()
    pp = {24: [0, 0], 25: [0, 0]}
    for name, item in full.items():
        if item["dtype"] != "BF16":
            raise ValueError(f"unexpected source dtype for {name}")
        component = ("expert" if ".mlp.experts." in name else "router" if ".mlp.gate." in name
                     else "input_embedding" if name == "model.embed_tokens.weight"
                     else "output_head" if name == "lm_head.weight"
                     else "attention" if ".self_attn." in name else "norm")
        source_params[component] += prod(item["shape"])
    for name, item in quant.items():
        start, end = item["data_offsets"]
        size = end-start
        expert = re.search(r"\.mlp\.experts\.(\d+)\.", name)
        if expert:
            suffix = name.rsplit("_", 1)[-1]
            expected = {"scale": "BF16", "packed": "I32", "shape": "I64"}[suffix]
            expert_bytes[int(expert[1])] += size
        else:
            suffix, expected = "dense", "BF16"
        if item["dtype"] != expected:
            raise ValueError(f"unexpected target dtype for {name}")
        stored[suffix] += size
        layer = re.search(r"^model\.layers\.(\d+)\.", name)
        if layer:
            for cut, sizes in pp.items():
                sizes[int(int(layer[1]) >= cut)] += size
        else:
            side = {"model.embed_tokens.weight":0,"model.norm.weight":1,"lm_head.weight":1}[name]
            for sizes in pp.values():
                sizes[side] += size
    if set(expert_bytes) != set(range(experts)) or len(set(expert_bytes.values())) != 1:
        raise ValueError("expected every expert index to have equal checkpoint payload across all layers")
    by_layout = {}
    for directory in layout_dirs:
        ranks = {}
        assigned = []
        for path in sorted(directory.glob("expert-map-*.jsonl")):
            for row in map(json.loads, path.read_text().splitlines()):
                ids = [int(v) for v in re.findall(r"\d+->(\d+)", row["local_to_global"])]
                if row["ep_rank"] in ranks:
                    raise ValueError("duplicate EP owner rank")
                ranks[row["ep_rank"]] = stored["dense"]+sum(expert_bytes[i] for i in ids)
                assigned.extend(ids)
        if sorted(assigned) != list(range(experts)):
            raise ValueError(f"invalid or missing owner map in {directory}")
        by_layout[directory.name] = dict(sorted(ranks.items()))
    total = source_params.total()
    active_experts = source_params["expert"] * selected // experts
    active = total - source_params["expert"] + active_experts
    kv_per_layer = 2*cfg["num_key_value_heads"]*cfg["head_dim"]*2
    return {"source":str(source),"export":str(target),"bf16_parameters_by_component":source_params,
            "total_parameters":total,"routed_expert_parameters_selected_per_token":active_experts,
            "active_count_including_full_embeddings_and_head":active,
            "active_count_single_input_embedding_row_and_full_output_head":
                active-source_params["input_embedding"]+cfg["hidden_size"],
            "w4_checkpoint_tensor_bytes":stored,"w4_checkpoint_tensor_bytes_total":stored.total(),
            "w4_checkpoint_bytes_by_observed_ep_rank":by_layout,
            "w4_checkpoint_bytes_by_pp_stage_at_cut":pp,
            "bf16_kv_bytes_per_token_per_layer":kv_per_layer,
            "bf16_kv_bytes_per_token_all_layers":kv_per_layer*layers}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("target",type=Path)
    parser.add_argument("ep_runs",type=Path,nargs="+")
    args=parser.parse_args()
    print(json.dumps(account(args.source,args.target,args.ep_runs),indent=2))
