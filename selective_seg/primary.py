"""Consolidate completed primary runs. Bootstrap images jointly across fixed seeds."""

import csv, json
from pathlib import Path
import numpy as np
from .context_study import city
from .iou_gate import score
from .official import metrics


def compare(a, b):
    n = a.shape[1]

    def delta(x, y):
        return (score(x) - metrics(y)).mean(0)

    observed = delta(a.sum(1), b.sum(1))
    rng = np.random.default_rng(42)
    samples = []
    for _ in range(100):
        w = rng.multinomial(n, np.full(n, 1 / n), size=100)
        pool = lambda z: np.einsum("bi,sijk->sbjk", w, z, optimize=True)
        samples.extend(delta(pool(a), pool(b)))
    boot = np.array(samples)
    return dict(
        delta=float(observed),
        ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
        p=float((1 + np.sum(abs(boot - observed) >= abs(observed))) / 10001),
    )


def classes(m):
    for i in range(int(len(m) == 7), len(m)):
        t = int(m[i, i])
        r = int(m[i].sum())
        p = int(m[:, i].sum())
        div = lambda a, b: a / b if b else None
        yield dict(
            class_index=i - int(len(m) == 7),
            iou=div(t, r + p - t),
            precision=div(t, p),
            recall=div(t, r),
            f1=div(2 * t, p + r),
        )


def main(root=Path("runs/primary")):
    rows = []
    tests = []
    for ds in ["inria", "deepglobe"]:
        pairs = {}
        reference = None
        for seed in [11, 23, 37]:
            f = root / ds / str(seed) / "rue"
            if not (f / "full.complete").exists():
                continue
            meta = dict(dataset=ds, seed=seed)
            live = json.loads((f / "live.json").read_text())
            live.pop("counts")
            rows.append(dict(meta, kind="live", **live))
            for k, item in json.loads((f / "report.json").read_text()).items():
                rows.append(
                    dict(
                        meta,
                        kind="curve",
                        k=int(k),
                        fraction=item["fraction"],
                        iou=item["results"]["fixed/gate"]["iou"],
                    )
                )
            for name in ["rue", "isdnet"]:
                with np.load(f / "official" / name / "paired.npz") as z:
                    ids = z["ids"].tolist()
                    a = z["gate"]
                    b = z["external"]
                if reference is not None and ids != reference:
                    raise ValueError("unpaired IDs")
                reference = ids
                pairs.setdefault(name, []).append((a, b))
                for model, m in [(name, b), ("gate", a)]:
                    if model == "gate" and name == "isdnet":
                        continue
                    for row in classes(m.sum(0)):
                        rows.append(dict(meta, kind="class", model=model, **row))
                    fn = score if model == "gate" else metrics
                    rows.append(
                        dict(meta, kind="overall", model=model, iou=float(fn(m.sum(0))))
                    )
                    if ds == "inria":
                        cities = np.array([city(dict(id=i)) for i in ids])
                        for c in np.unique(cities):
                            rows.append(
                                dict(
                                    meta,
                                    kind="city",
                                    model=model,
                                    city=str(c),
                                    images=int(sum(cities == c)),
                                    iou=float(fn(m[cities == c].sum(0))),
                                )
                            )
        for name, v in pairs.items():
            if len(v) == 3:
                tests.append(
                    dict(
                        dataset=ds,
                        kind="paired",
                        baseline=name,
                        **compare(*map(np.stack, zip(*v))),
                    )
                )
    if len(tests) == 4:
        last = 0
        for i, t in enumerate(sorted(tests, key=lambda t: t["p"])):
            last = max(last, min(1, (4 - i) * t["p"]))
            t["holm_p"] = last
    rows += tests
    if not rows:
        return
    for ext in ["csv", "json"]:
        path = root / ("summary." + ext)
        tmp = path.with_suffix(".tmp")
        with tmp.open("w") as h:
            if ext == "json":
                json.dump(rows, h, indent=2, allow_nan=False)
            else:
                writer = csv.DictWriter(h, fieldnames=sorted(set().union(*rows)))
                writer.writeheader()
                writer.writerows(rows)
        tmp.replace(path)


if __name__ == "__main__":
    main()
