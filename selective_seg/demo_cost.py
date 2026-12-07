"""Live CPU benchmark for a held-out Inria image."""
import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .context_study import Pipeline, load_segmenter, read_sample, tiles

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default="chicago29")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--budgets", nargs="+", type=int, default=[20, 50, 75])
    args = parser.parse_args()
    if args.repeats < 1 or any(b <= 0 or b >= 100 for b in args.budgets):
        parser.error("Use positive repeats and intermediate budgets from 1 to 99")
    torch.set_num_threads(2)
    root = Path("runs/full-inria-s42/rue")
    spec = json.loads((root / "protocol.json").read_text())
    cfg = spec["config"]
    record = next(r for r in spec["records"] if r["id"] == args.image and r["split"] == "test")
    out = Path("demo_all_outputs") / args.image
    out.mkdir(parents=True, exist_ok=True)
    def load(stage):
        return load_segmenter(root / (stage + ".pt"), cfg, stage, "cpu")[0].eval()
    pipe = Pipeline(cfg, load("coarse"), None, load("high"), device="cpu")
    im, y = read_sample(record, cfg)
    truth = np.asarray(y)
    valid = (truth == 0) | (truth == 1)
    grid = list(tiles(*im.shape[-2:], cfg["tile_size"]))
    clock = time.perf_counter

    @torch.inference_mode()
    def run(method, budget):
        start = clock()
        pc, _ = pipe.overview(im)
        mask = pc[0].argmax(0)
        coarse_end = clock()
        if method == "full":
            chosen = grid
        elif method == "coarse":
            chosen = []
        else:
            p = pc[0]
            if method == "margin":
                signal = 1 - (p[0] - p[1]).abs()
            else:
                signal = -(p * p.clamp_min(1e-8).log()).sum(0)
            scores = [float(signal[i:i+h,j:j+w].mean()) for i,j,h,w in grid]
            k = max(1, round(len(grid) * budget / 100))
            chosen = [grid[t] for t in np.argsort(-np.asarray(scores), kind="stable")[:k]]
        selected = clock()
        for tile in chosen:
            i,j,h,w = tile
            mask[i:i+h,j:j+w] = pipe.refine(im, pc, tile, 2)
        end = clock()
        pred = mask.numpy()
        return dict(method=method, budget=budget, calls=len(chosen), tiles=len(grid),
                    iou_pct=100 * ((pred == 1) & (truth == 1)).sum() /
                    max(1, (((pred == 1) | (truth == 1)) & valid).sum()),
                    coarse_ms=1000*(coarse_end-start), selector_ms=1000*(selected-coarse_end),
                    refine_ms=1000*(end-selected), total_ms=1000*(end-start))

    jobs = [("full",100), ("coarse",0)] + [(m,b) for b in sorted(set(args.budgets))
                                             for m in ("entropy","margin")]
    print("Warming up on CPU", flush=True)
    run("entropy", 1)
    rows = []
    rng = np.random.default_rng(42)
    with (out / "timings.csv").open("w", newline="") as f:
        for repeat in range(args.repeats):
            for index in rng.permutation(len(jobs)):
                row = run(*jobs[index])
                row["repeat"] = repeat + 1
                if not rows:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                rows.append(row)
                writer.writerow(row)
                f.flush()
                print(row, flush=True)
    summary = []
    for method,budget in jobs:
        group = [r for r in rows if (r["method"], r["budget"]) == (method,budget)]
        row = dict(method=method, budget=budget)
        for key in ("calls","tiles","iou_pct","coarse_ms","selector_ms","refine_ms","total_ms"):
            row[key] = statistics.median(r[key] for r in group)
        if method == "full":
            full = row["total_ms"]
        row["speedup_vs_full"] = full / row["total_ms"]
        row["time_saved_pct"] = 100 * (1 - row["total_ms"] / full)
        row["images_per_second"] = 1000 / row["total_ms"]
        summary.append(row)
    with (out / "cost.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    for method in ("entropy", "margin"):
        points = [summary[1]] + [r for r in summary if r["method"] == method] + [summary[0]]
        plt.plot([r["total_ms"]/1000 for r in points], [r["iou_pct"] for r in points],
                 "o-", label=method)
    plt.xlabel("Median CPU inference time (seconds)")
    plt.ylabel("Building IoU (%)")
    plt.title(args.image)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "cost.png", dpi=180)
    print(out.resolve())

if __name__ == "__main__":
    main()
