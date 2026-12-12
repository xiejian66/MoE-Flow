"""Recompute the handoff's synthetic microbenchmarks solely from their raw timing windows."""
import csv
import hashlib
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "moe-ep-topology-study"
OUT = ROOT / "runs/historical-replay"


def records(path, marker):
    for line in path.read_text(encoding="utf8").splitlines():
        if line.startswith(marker + " "):
            yield json.loads(line[len(marker) + 1:])


def csv_out(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf8") as f:
        table = csv.DictWriter(f, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    layouts = []
    timing = []
    source = SRC / "straggler/isolation.log"
    sources = [source]
    for row in records(source, "ISOLATION"):
        median = statistics.median(row["samples_ms"])
        assert abs(median - row["median_ms"]) < 0.000011
        layouts.append(dict(layout=row["layout"], members=",".join(map(str, row["members"])),
                            total_tokens=row["all_tokens"], rows_per_rank=row["rows_per_rank"],
                            windows=len(row["samples_ms"]), median_ms=round(median, 5)))
    for name in ("bench", "repeat"):
        source = SRC / f"high-concurrency/{name}.log"
        sources.append(source)
        for row in records(source, "CUDA_BOUNDARY"):
            for method, samples in row["windows_ms"].items():
                median = statistics.median(samples)
                assert abs(median - row["median_ms"][method]) < 0.000011
                raw = (row["rows"] if method in ("native_bf16", "raw_pack")
                       else row["decode_rows"] if method == "fused_prefill_only" else 0)
                timing.append(dict(source=name, rows=row["rows"], decode_rows=row["decode_rows"],
                                   method=method, payload_bytes=8192*raw+6176*(row["rows"]-raw),
                                   windows=len(samples), median_ms=round(median, 5)))
    csv_out("collective.csv", layouts)
    csv_out("boundary.csv", timing)
    (OUT / "sources.sha256").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT).as_posix()}\n"
        for p in sources), encoding="ascii")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.2, 4.2), layout="constrained")
    for key, label, color in [("ep8", "EP8", "#4f7389"), ("ep7_without_gpu1", "EP7 without GPU 1", "#bd7650"),
                              ("ep7_without_gpu2", "EP7 without GPU 2", "#14765a")]:
        rows = sorted((r for r in layouts if r["layout"] == key), key=lambda r:r["total_tokens"])
        a.plot([r["total_tokens"] for r in rows], [r["median_ms"] for r in rows], "o-",
               label=label,color=color)
    a.set(xlabel="Tokens across all ranks", ylabel="Collective time (ms)",
          title="Fixed total tokens", xscale="log", yscale="log")
    a.set_xticks([56,224,1792], labels=["56","224","1792"],minor=False)
    for key, label, color in [("native_bf16", "BF16, two tensors", "#4f7389"),
            ("raw_pack","BF16, one packet","#bd7650"),("fused_all","INT8 hidden + BF16 residual","#14765a")]:
        for run in ("bench", "repeat"):
            rows = [r for r in timing if r["source"] == run and r["method"] == key and r["rows"] == r["decode_rows"]]
            b.plot([r["rows"] for r in rows], [r["median_ms"] for r in rows],
                   "o-" if run=="bench" else "x:", color=color, label=label if run=="bench" else None)
    b.set(xlabel="Pure decode rows", ylabel="Pack + transfer + unpack (ms)",
          title="GPU 2 to GPU 1, two independent launches", xscale="log", yscale="log")
    b.set_xticks([1,16,64,128,256], labels=["1","16","64","128","256"])
    for ax in (a,b):
        ax.legend(frameon=False, fontsize=8)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Handoff microbenchmarks on RTX 4060 Ti", fontsize=14)
    fig.savefig(OUT / "microbenchmarks.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
