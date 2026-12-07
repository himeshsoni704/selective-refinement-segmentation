"""Pinned upstream training, inference and paired image-level evaluation."""

import runpy
import argparse, hashlib, json, os, subprocess
from pathlib import Path
import numpy as np
from PIL import Image
from .data import read_sample
from .iou_gate import score, choose

PINS = {
    "rue": ("Qinrong-NKU/RUE", "ccbfce227bee663b18b10c72132739b7b8747908"),
    "isdnet": ("cedricgsh/ISDNet", "7341335677fd6201457b321e1e6368feb7ad647e"),
}


def checkout(name, src):
    repo, sha = PINS[name]
    if not src.exists():
        subprocess.run(
            ["git", "clone", "https://github.com/" + repo + ".git", str(src)],
            check=True,
        )
        subprocess.run(["git", "checkout", "--detach", sha], cwd=src, check=True)

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=src, text=True).strip()

    if git("rev-parse", "HEAD") != sha or git(
        "status", "--porcelain", "--untracked-files=no"
    ):
        raise ValueError("Wrong or modified upstream checkout: " + str(src))


def stage(spec, root):
    cfg = spec["config"]
    dg = cfg["classes"] == 6
    splits = {}
    for role in ("train", "val", "test"):
        folder = root / role
        folder.mkdir(parents=True, exist_ok=True)
        ids = []
        for i, r in enumerate(spec["records"]):
            if r["split"] != role:
                continue
            key = "im%05d" % i
            ids.append(key)
            dest = folder / (key + ("_sat.jpg" if dg else "_sat.tif"))
            mask = folder / (key + "_mask.png")
            if not dest.exists():
                dest.symlink_to(Path(r["image"]).resolve(strict=True))
            if not mask.exists():
                _, y = read_sample(r, cfg)
                y = np.asarray(y)
                if dg:
                    y = np.where(y == 255, 0, y + 1)
                tmp = mask.with_suffix(".tmp.png")
                Image.fromarray(y.astype("uint8")).save(tmp)
                tmp.replace(mask)
        if not ids:
            raise ValueError("empty " + role)
        path = root / (role + ".txt")
        path.write_text("\n".join(ids) + "\n")
        splits[role] = dict(
            data_root=str(root), img_dir=role, ann_dir=role, split=str(path)
        )
    return splits


def metrics(mat):
    if mat.shape[-1] == 2:
        return score(mat)
    tp = np.diagonal(mat, axis1=-2, axis2=-1)[..., 1:]
    union = mat.sum(-1)[..., 1:] + mat.sum(-2)[..., 1:] - tp
    return (tp / np.maximum(1, union)).sum(-1) / np.maximum(1, (union > 0).sum(-1))


def paired(gate, other, seed):
    idx = np.random.default_rng(seed).integers(len(gate), size=(10000, len(gate)))
    delta = score(gate[idx].sum(1)) - metrics(other[idx].sum(1))
    return dict(
        gate_minus_external=float(score(gate.sum(0)) - metrics(other.sum(0))),
        paired_image_ci95=np.quantile(delta, [0.025, 0.975]).tolist(),
    )


def evaluate(fold, work, spec):
    import joblib

    gate = joblib.load(fold / "gate.joblib")
    if not json.loads((fold / "live.json").read_text())["matches_cache"]:
        raise ValueError("unverified gate cache")
    c = spec["config"]["classes"]
    size = 7 if c == 6 else 2
    ours, other, ids = [], [], []
    for i, r in enumerate(spec["records"]):
        if r["split"] != "test":
            continue
        key = "im%05d" % i
        ids.append(r["id"])
        y = np.array(Image.open(work / "data/test" / (key + "_mask.png")))
        pred = np.load(work / (key + ".npy"), allow_pickle=False)
        if (
            pred.shape != y.shape
            or pred.dtype.kind not in "iu"
            or pred.min() < 0
            or pred.max() >= size
        ):
            raise ValueError("bad output " + key)
        valid = y != 0 if c == 6 else y != 255
        other.append(
            np.bincount(
                size * y[valid].astype("int64") + pred[valid].astype("int64"),
                minlength=size * size,
            ).reshape(size, size)
        )
        with np.load(fold / f"{i}.npz") as z:
            x, cm = z["x"], z["cm"]
        a = choose(gate.predict(x)[None], max(1, round(0.2 * len(x))))[0]
        ours.append(cm[np.arange(len(a)), a].sum(0))
    ours, other = np.array(ours), np.array(other)
    if ours.sum(0).tolist() != json.loads((fold / "live.json").read_text())["counts"]:
        raise ValueError("gate cache changed")
    if not np.array_equal(other.sum((1, 2)), ours.sum((1, 2))):
        raise ValueError("pixel mismatch")
    np.savez(work / "paired.npz", ids=ids, gate=ours, external=other)
    result = dict(
        iou=float(metrics(other.sum(0))),
        images=len(ids),
        confusion=other.sum(0).tolist(),
        **paired(ours, other, spec["config"]["seed"]),
    )
    (work / "scores.json").write_text(json.dumps(result, indent=2))
    print(work, result, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("fold", type=Path)
    p.add_argument("--model", choices=["both", *PINS], default="both")
    p.add_argument("--legacy", type=Path)
    p.add_argument("--stdc", type=Path)
    p.add_argument("--sources", type=Path, default=Path("runs/upstream"))
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    fold = args.fold.resolve()
    spec = json.loads((fold / "protocol.json").read_text())
    if not args.prepare and (not args.legacy or not args.stdc):
        p.error("supply --legacy and --stdc")
    for name in (PINS if args.model == "both" else [args.model]):
        src = args.sources.resolve() / name
        src.parent.mkdir(parents=True, exist_ok=True)
        checkout(name, src)
        work = fold / ("official-smoke" if args.smoke else "official") / name
        work.mkdir(parents=True, exist_ok=True)
        record = dict(pin=list(PINS[name]), protocol=spec, gpus=args.gpus)
        lock = work / "study.json"
        if lock.exists() and json.loads(lock.read_text()) != record:
            raise ValueError("changed study")
        lock.write_text(json.dumps(record, indent=2))
        splits = stage(spec, work / "data")
        suffix = "DeepGlobe" if spec["config"]["classes"] == 6 else "InriaAerial"
        (base,) = (src / "configs/isdnet").glob("*_" + suffix + ".py")
        cfg = work / "baseline.py"
        dataset_file = (
            "deepglobe_1224x1224.py" if suffix == "DeepGlobe" else "aeril_2500x2500.py"
        )
        pipeline = runpy.run_path(str(src / "configs/_base_/datasets" / dataset_file))[
            "train_pipeline"
        ]
        for transform in pipeline:
            if transform["type"] == "LoadAnnotationsRGB2Id":
                transform["type"] = "LoadAnnotations"
        splits["train"]["pipeline"] = pipeline
        if name == "isdnet" and suffix == "InriaAerial":
            # The pooled BatchNorm input has one spatial value per image.
            splits["samples_per_gpu"] = 2
        cfg.write_text(
            "_base_ = "
            + repr([str(base)])
            + "\ndata = "
            + repr(splits)
            + "\n"
            + (
                "runner=dict(max_iters=2)\ncheckpoint_config=dict(interval=2)\nevaluation=dict(interval=2)\n"
                if args.smoke
                else ""
            )
        )
        if args.prepare:
            continue
        py = str(args.legacy.absolute())
        weight = args.stdc.resolve(strict=True)
        digest = hashlib.sha256(weight.read_bytes()).hexdigest()
        stamp = work / "stdc.sha256"
        if stamp.exists() and stamp.read_text() != digest:
            raise ValueError("changed initialization")
        stamp.write_text(digest)
        link = work / "STDCNet813M_73.91.tar"
        if not link.exists():
            link.symlink_to(weight)
        if link.resolve() != weight:
            raise ValueError("changed STDC path")
        env = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join(
                map(str, [src, src / "mmseg/models/decode_heads"])
            ),
        )

        def launch(cmd):
            subprocess.run([py, *map(str, cmd)], cwd=work, env=env, check=True)

        latest = work / "checkpoints/latest.pth"
        if not (work / "trained").exists():
            launch(
                [
                    "-m",
                    "torch.distributed.launch",
                    "--nproc_per_node=" + str(args.gpus),
                    src / "tools/train.py",
                    cfg,
                    "--launcher",
                    "pytorch",
                    "--work-dir",
                    latest.parent,
                    "--seed",
                    spec["config"]["seed"],
                ]
                + (["--resume-from", latest] if latest.exists() else [])
            )
            if not latest.exists():
                raise FileNotFoundError(latest)
            (work / "trained").touch()
        if not (work / "exported").exists():
            launch([src / "tools/test.py", cfg, latest, "--out", "pred.pkl"])
            launch(["-c", EXPORT])
            (work / "exported").touch()
        if not args.smoke:
            evaluate(fold, work, spec)


EXPORT = """
import pickle,numpy as np
with open('pred.pkl','rb') as f: outputs=pickle.load(f)
ids=open('data/test.txt').read().splitlines()
if len(ids)!=len(outputs): raise ValueError('prediction count')
for key,pred in zip(ids,outputs):
    if isinstance(pred,str): pred=np.load(pred,allow_pickle=False)
    np.save(key+'.npy',np.asarray(pred).squeeze(),allow_pickle=False)
"""

if __name__ == "__main__":
    main()
