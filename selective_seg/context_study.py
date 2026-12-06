"""Run from the repository root. See CONTEXT_STUDY.md."""

import argparse
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch

from .data import load_config, read_manifest, read_sample
from .engine import Pipeline, load_segmenter
from .geometry import tiles
from .iou_gate import counts, evaluate, fit_gate, score
from .training import train_segmenter

CITIES = ("austin", "chicago", "kitsap", "vienna", "tyrol-w")


def discover(root, dataset):
    rows = []
    for p in sorted(root.rglob("*")):
        if dataset == "inria":
            if p.parent.name.lower() != "images" or p.suffix.lower() not in (
                ".tif",
                ".tiff",
            ):
                continue
            mask = p.parent.parent / "gt" / p.name
            key = p.stem
        else:
            if not p.name.endswith("_sat.jpg"):
                continue
            mask = p.with_name(p.name.replace("_sat.jpg", "_mask.png"))
            key = p.stem[:-4]
        if mask.exists():
            rows.append(dict(id=key, image=str(p.resolve()), mask=str(mask.resolve())))
    return rows


def city(r):
    return re.sub(r"[_-]?\d+$", "", Path(str(r["id"])).stem.lower()).replace(
        "westtyrol", "tyrol-w"
    )


def split(rows, dataset, fold, seed, tiny=False):
    rows = sorted(rows, key=lambda r: r["id"])
    for field in ("id", "image", "mask"):
        if len({r[field] for r in rows}) != len(rows):
            raise ValueError("duplicate " + field)
    random.Random(seed).shuffle(rows)
    if tiny:
        sizes = [4, 2, 2, 2]
        rows = rows[:10]
    elif fold in ("rue", "published"):
        train, val, test = (126, 27, 27) if dataset == "inria" else (454, 207, 142)
        gate = 14 if dataset == "inria" else 60
        if fold == "published":
            if any(
                sum(r.get("split") == s for r in rows) != n
                for s, n in zip(("train", "val", "test"), (train, val, test))
            ):
                raise ValueError(
                    "published requires a full manifest with RUE split counts"
                )
            rows.sort(key=lambda r: ("train", "val", "test").index(r["split"]))
        sizes = [train, val - gate, gate, test]
    elif dataset == "inria":
        if any(sum(city(r) == c for r in rows) != 36 for c in CITIES):
            raise ValueError("Expected 36 per city. Check Inria IDs, e.g. tyrol-w1.")
        if fold == "mixed":
            sizes = [120, 15, 15, 30]
            rows = [
                r
                for start, end in [(0, 24), (24, 27), (27, 30), (30, 36)]
                for c in CITIES
                for r in [q for q in rows if city(q) == c][start:end]
            ]
        else:
            if fold not in CITIES:
                raise ValueError(fold)
            rows.sort(key=lambda r: city(r) == fold)
            sizes = [116, 14, 14, 36]
    else:
        sizes = [560, 60, 60, 123]
    if sum(sizes) != len(rows):
        raise ValueError(f"Expected {sum(sizes)} labeled pairs, found {len(rows)}")
    roles = [
        role
        for role, size in zip(("train", "val", "selector", "test"), sizes)
        for _ in range(size)
    ]
    return [dict(r, split=s) for r, s in zip(rows, roles)]


def features(im, p):
    h = -(p * p.clamp_min(1e-8).log()).sum(0)
    top = p.topk(2, dim=0).values
    grey = im.mean(0)
    edge = sum((grey - grey.roll(1, d)).abs().mean() for d in (0, 1))
    lap = sum(grey.roll(j, d) for j in (-1, 1) for d in (0, 1)) - 4 * grey
    return [
        float(h.quantile(0.9) if len(p) == 2 else h.mean()),
        float(1 - (top[0] - top[1]).mean()),
        float(edge),
        float(lap.var(unbiased=False)),
        float(h.mean()),
        float(h.std(unbiased=False)),
        *p.mean((1, 2)).tolist(),
        *im.mean((1, 2)).tolist(),
        *im.std((1, 2), unbiased=False).tolist(),
    ]


@torch.no_grad()
def extract(pipe, free, im, y):
    pc, _ = pipe.overview(im)
    c = pc.shape[1]
    uniform = torch.full_like(pc, 1 / c)
    shifted = pc.roll(pc.shape[-1] // 2, -1)
    xx, cm = [], []
    for tile in tiles(*y.shape, pipe.cfg["tile_size"]):
        i, j, h, w = tile
        sl = np.s_[i : i + h, j : j + w]
        p = pc[0, :, i : i + h, j : j + w]
        xx.append(features(im[:, i : i + h, j : j + w], p))
        masks = [
            p.argmax(0),
            free.refine(im, pc, tile, 2),
            *[pipe.refine(im, q, tile, 2) for q in (pc, uniform, shifted)],
        ]
        cm.append([counts(y[sl], m, c) for m in masks])
    return np.array(xx), np.array(cm)


@torch.no_grad()
def predict(pipe, free, gate, im, k, audit=False):
    from .iou_gate import choose

    pc, _ = pipe.overview(im)
    grid = tiles(*im.shape[-2:], pipe.cfg["tile_size"])
    x = [
        features(im[:, i : i + h, j : j + w], pc[0, :, i : i + h, j : j + w])
        for i, j, h, w in grid
    ]
    actions = choose(gate.predict(x)[None], k)[0]
    mask = pc[0].argmax(0)
    before = mask.clone() if torch.is_tensor(mask) else mask.copy() if audit else None
    for tile, a in zip(grid, actions):
        if a:
            i, j, h, w = tile
            runner = free if a == 1 else pipe
            mask[i : i + h, j : j + w] = runner.refine(im, pc, tile, 2)
    return (mask, before, actions) if audit else mask


def benchmark(records, cfg, pipe, free, gate, k):
    mats, times = [], []
    gpu = (
        str(cfg.get("bench_device", "cuda")).startswith("cuda")
        and torch.cuda.is_available()
    )
    totals = np.zeros(4, dtype=np.int64)
    hist = np.zeros(3, dtype=np.int64)
    for r in records:
        if r["split"] != "test":
            continue
        if not times:
            predict(pipe, free, gate, read_sample(r, cfg)[0], k)
            if gpu:
                torch.cuda.reset_peak_memory_stats()
        if gpu:
            torch.cuda.synchronize()
        start = time.perf_counter()
        im, y = read_sample(r, cfg)
        pred, before, actions = predict(pipe, free, gate, im, k, True)
        if gpu:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
        mats.append(counts(y, pred, cfg["classes"]))
        valid = (np.asarray(y) >= 0) & (np.asarray(y) < cfg["classes"])
        old = np.asarray(before)[valid] == np.asarray(y)[valid]
        new = np.asarray(pred)[valid] == np.asarray(y)[valid]
        totals += [(~old & new).sum(), (old & ~new).sum(), (~old).sum(), old.sum()]
        hist += np.bincount(actions, minlength=3)
    c, d, w, r = map(int, totals)
    return dict(
        counts=sum(mats).tolist(),
        mean_ms=float(np.mean(times) * 1000),
        images_s=float(1 / np.mean(times)),
        peak_allocated_bytes=torch.cuda.max_memory_allocated() if gpu else None,
        k=k,
        actions=hist.tolist(),
        corrected=c,
        damaged=d,
        correction_rate=c / w if w else None,
        damage_rate=d / r if r else None,
    )


def train(cfg, rows, path, stage, device, steps):
    path.mkdir(parents=True, exist_ok=True)
    flag = path / (stage + ".done")
    if not flag.exists():
        train_segmenter(
            cfg,
            rows,
            path,
            stage,
            device,
            steps,
            resume=(path / (stage + "_latest.pt")).exists(),
        )
        flag.touch()
    return load_segmenter(path / (stage + ".pt"), cfg, stage, device)[0]


def run(args, rows, fold):
    out = args.out / fold
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config("configs/" + args.dataset + "_rgb.json")
    cfg.update(seed=args.seed, coarse_size=1024 if args.dataset == "inria" else 612)
    cfg["training"].update(
        augment=True,
        checkpoint_metric="miou",
        validation_images=0,
        validate_every=500,
        log_every=25,
    )
    if args.tiny:
        cfg.update(backbone="tiny", coarse_size=64, tile_size=32, border=8, low_size=32)
    records = split(
        rows,
        args.dataset,
        fold,
        args.seed if args.split_seed is None else args.split_seed,
        args.tiny,
    )
    lock = out / "protocol.json"
    spec = json.dumps(
        dict(config=cfg, records=records, steps=args.steps, dense=args.dense), indent=2
    )
    if lock.exists() and lock.read_text() != spec:
        raise ValueError("Protocol changed. Use a fresh output directory.")
    lock.write_text(spec)
    (out / "manifest.json").write_text(json.dumps(records, indent=2))
    print(
        fold,
        {
            s: sum(r["split"] == s for r in records)
            for s in ("train", "val", "selector", "test")
        },
        flush=True,
    )
    if args.plan:
        return
    device = args.device
    coarse, high, plain = [
        train(cfg, records, out, s, device, args.steps[0 if s == "coarse" else 1])
        for s in ("coarse", "high", "free")
    ]
    pipe = Pipeline(cfg, coarse, None, high, device=device)
    free = Pipeline(cfg, coarse, None, plain, device=device)

    def cached(role):
        data = []
        for i, r in enumerate(records):
            if r["split"] != role:
                continue
            path = out / f"{i}.npz"
            if not path.exists():
                print("cache", fold, role, r["id"], flush=True)
                x, cm = extract(pipe, free, *read_sample(r, cfg))
                tmp = path.with_suffix(".tmp.npz")
                np.savez(tmp, x=x, cm=cm)
                tmp.replace(path)
            with np.load(path) as z:
                data.append((z["x"], z["cm"]))
        return tuple(np.stack(a) for a in zip(*data))

    import joblib

    gate = fit_gate(*cached("selector"), args.seed)
    joblib.dump(gate, out / "gate.joblib")
    x, cm = cached("test")
    report = {}
    for k in sorted({max(1, round(f * x.shape[1])) for f in (0.1, 0.2, 0.3, 0.5)}):
        report[str(k)] = dict(
            fraction=k / x.shape[1], results=evaluate(x, cm, gate, k, args.seed)
        )
        print(fold, k, report[str(k)]["results"]["fixed/gate"]["iou"], flush=True)
        (out / "report.json").write_text(json.dumps(report, indent=2))
    k = max(1, round(0.2 * x.shape[1]))
    live = benchmark(records, dict(cfg, bench_device=args.device), pipe, free, gate, k)
    live["matches_cache"] = (
        live["counts"] == report[str(k)]["results"]["fixed/gate"]["counts"]
    )
    (out / "live.json").write_text(json.dumps(live, indent=2))
    if not live["matches_cache"]:
        raise RuntimeError("Live routing differs from cached evaluation")
    dense = {}
    for scale in args.dense:
        dc = dict(cfg, coarse_size=round(cfg["coarse_size"] * scale))
        model = (
            coarse
            if scale == 1
            else train(
                dc, records, out / f"dense-{scale}", "coarse", device, args.steps[0]
            )
        )
        runner = Pipeline(dc, model, None, None, device=device)
        mats, times = [], []
        for r in records:
            if r["split"] != "test":
                continue
            im, y = read_sample(r, cfg)
            if not times:
                runner.overview(im)
            start = time.perf_counter()
            pred = runner.overview(im)[0][0].argmax(0)
            times.append(time.perf_counter() - start)
            mats.append(counts(y, pred, cfg["classes"]))
        dense[str(scale)] = dict(
            size=dc["coarse_size"],
            iou=float(score(sum(mats))),
            counts=sum(mats).tolist(),
            mean_ms=1000 * np.mean(times),
        )
        (out / "dense.json").write_text(json.dumps(dense, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["inria", "deepglobe"], required=True)
    p.add_argument(
        "--data",
        type=Path,
        required=True,
        help="raw dataset directory or complete JSON manifest",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--fold", default="mixed", choices=["mixed", "all", "rue", "published", *CITIES]
    )
    p.add_argument("--steps", nargs=2, type=int, default=[20000, 30000])
    p.add_argument("--dense", nargs="+", type=float, default=[1, 1.5, 2])
    p.add_argument("--split-seed", type=int)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--plan", action="store_true")
    args = p.parse_args()
    if args.dataset == "deepglobe" and args.fold not in ("mixed", "rue", "published"):
        p.error("DeepGlobe uses mixed, rue or published")
    if min(args.steps) <= 0 or min(args.dense) <= 0:
        p.error("steps and scales must be positive")
    rows = (
        read_manifest(args.data)
        if args.data.is_file()
        else discover(args.data, args.dataset)
    )
    for fold in (("mixed", *CITIES) if args.fold == "all" else [args.fold]):
        run(args, rows, fold)


if __name__ == "__main__":
    main()
