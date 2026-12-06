"""Evaluate third-party test predictions exported as indexed arrays."""

import argparse
import json
from pathlib import Path

import numpy as np
from .data import read_sample
from .iou_gate import counts, score


def main():
    p = argparse.ArgumentParser()
    p.add_argument("fold", type=Path)
    p.add_argument("predictions", type=Path)
    args = p.parse_args()
    spec = json.loads((args.fold / "protocol.json").read_text())
    cfg = spec["config"]
    c = cfg["classes"]
    matrices = []
    for r in spec["records"]:
        if r["split"] != "test":
            continue
        _, y = read_sample(r, cfg)
        pred = np.load(args.predictions / (r["id"] + ".npy"), allow_pickle=False)
        if (
            pred.shape != tuple(y.shape)
            or pred.dtype.kind not in "iu"
            or pred.min() < 0
            or pred.max() >= c
        ):
            raise ValueError("Invalid indexed prediction for " + r["id"])
        matrices.append(counts(y, pred.astype(np.int64), c))
    mat = sum(matrices)
    print(
        json.dumps(
            dict(images=len(matrices), iou=float(score(mat)), counts=mat.tolist())
        )
    )


if __name__ == "__main__":
    main()
