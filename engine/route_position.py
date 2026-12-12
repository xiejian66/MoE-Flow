"""Audit ordered and unordered top-8 expert lists for each matched input position and layer."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

from route_pair import capture, compare


def aggregate(rows):
    n = len(rows)
    exact = sum(r["same_order"] for r in rows)
    same = sum(r["shared"] == 8 for r in rows)
    return dict(token_layers=n, ordered_equal=exact, ordered_equal_fraction=exact/n,
                set_equal=same, set_equal_fraction=same/n, order_only_change=same-exact,
                set_change=n-same, mean_shared=sum(r["shared"] for r in rows)/n,
                **{f"shared_{j}": sum(r["shared"] == j for r in rows) for j in range(9)})


def write(path, rows):
    with path.open("x", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def details(a, b, out):
    pair = compare(a, b)
    raw, positions, layers, summary = [], [], [], {}
    stop = pair["common_forwarded_prefix"]
    split = pair["prompt_tokens"]
    for phase, start, end in (("prefill", 0, split), ("decode", split, stop)):
        if start >= end:
            continue
        records = []
        by_layer = defaultdict(list)
        for i in range(start, end):
            token = dict(phase=phase, offset=i, token_id=a["forwarded"][i])
            per_token = []
            for layer in range(48):
                left, right = (r["routes"][i, layer].tolist() for r in (a, b))
                if any(len(set(x)) != 8 or min(x) < 0 or max(x) >= 128 for x in (left, right)):
                    raise ValueError(f"invalid selected experts at offset {i} layer {layer}")
                shared = sorted(set(left) & set(right))
                row = dict(**token, layer=layer, same_order=int(left == right), shared=len(shared),
                           left_top8=json.dumps(left), right_top8=json.dumps(right),
                           common_experts=json.dumps(shared))
                per_token.append(row)
                by_layer[layer].append(row)
            records.extend(per_token)
            positions.append(dict(**token, **aggregate(per_token)))
        raw.extend(records)
        layers.extend(dict(phase=phase, layer=i, **aggregate(rows)) for i, rows in by_layer.items())
        s = aggregate(records)
        ref = pair[phase]
        if (s["ordered_equal"] != ref["ordered_equal"] or s["set_change"] != ref["set_change"]
                or s["mean_shared"] != ref["average_shared_experts"]):
            raise ValueError(f"inconsistent vectorized and per-position counts for {phase}")
        summary[phase] = s
    out.mkdir(exist_ok=False)
    write(out / "assignments.csv", raw)
    write(out / "positions.csv", positions)
    write(out / "layers.csv", layers)
    meta = dict(left=a["name"], right=b["name"], response_sha256=pair["responses"],
                prompt_tokens=split, common_forwarded_prefix=stop,
                identical_output_ids=pair["identical_output_ids"], **summary,
                scope="Offsets and layers start at zero. Only identical forwarded prefixes are compared. "
                      "The final output is not fed back into the model. Top-8 lists retain the reported order.")
    (out / "summary.json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("left", "right", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    details(capture(args.left), capture(args.right), args.out)
