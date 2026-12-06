# Context reliability and pooled IoU study

Run from the repository root with Python 3.10+ and CUDA PyTorch in a virtual environment. Install with `python -m pip install -e '.[study,test]'`. The first full training run downloads nvidia/mit-b0. Point --data at the labeled Inria directory containing images/ and gt/ with matching TIFF names, or the DeepGlobe directory with *_sat.jpg and *_mask.png pairs. A complete repository JSON manifest with absolute or manifest-relative paths also works. Use standard 0/255 Inria masks and RGB DeepGlobe masks. Images must have equal tile grid sizes within each study.

    python -m pytest -q tests/test_iou_gate.py
    python -m selective_seg.context_study --dataset inria --data /data/inria/train --fold rue --out runs/inria42 --plan
    python -m selective_seg.context_study --dataset inria --data /data/inria/train --fold rue --out runs/inria42
    python -m selective_seg.context_study --dataset deepglobe --data /data/deepglobe/train --fold mixed --out runs/dg42
    python -m selective_seg.context_study --dataset inria --data /data/inria/train --fold all --out runs/geography42

Use --tiny --steps 2 2 --device cpu --dense 1 with a separate output directory for a ten-image wiring check only. It uses a tiny CNN. A GPU pilot can use --steps 100 100 --dense 1 in another directory. Never mix pilot and full outputs. --plan writes and locks the protocol without training. A complete fold trains five models by default (120,000 optimizer steps at batch size one). Dense training uses whole resized images, so reduce --dense to 1 1.5 before starting if VRAM is limited. Set --seed for independent repeats with distinct output roots. Repeating the same command resumes from the last validation checkpoint (500 steps) and completed image caches. Random streams restart on resume. Do not change input contents or code in place, or run concurrent writers on a fold.

## Split policy

| fold | segmenter train | checkpoint validation | gate fit | test |
|---|---:|---:|---:|---:|
| Inria mixed, stratified by city |120|15|15|30|
| Inria each held-out city |116|14|14|36|
| DeepGlobe mixed |560|60|60|123|
| Inria rue |126|13|14|27|
| DeepGlobe rue |454|147|60|142|

Inria all runs mixed plus five separately trained held-out cities. Individual folds are austin, chicago, kitsap, vienna and tyrol-w. Mixed and rue regenerate splits even for manifest inputs. The rue option matches outer counts in [Qin et al., CVPR 2025](https://github.com/Qinrong-NKU/RUE), with seeded membership. To preserve exact published membership use --fold published with the corresponding train/val/test manifest. Both protocols split validation internally to avoid fitting the gate on training or test examples. These are new experiments. Prior paper results and external scores are not directly comparable. Do not use test metrics to pick settings.

## Methods and logs

A coarse SegFormer-B0 initializes two full-resolution refiners with and without coarse probability input. Both train on matched crops. The two-output MLP uses coarse uncertainty, class proportions, RGB, edge and Laplacian statistics to regress the two changes in pooled IoU measured on the gate split. Keeping the coarse output has zero utility. Fixed gate fills exactly k calls. gate_cap spends up to k, skipping predicted losses. offline_shared pools the same total calls across all test images and requires future data. It is not an online controller. predict() performs actual selective inference. Cache generation deliberately executes every alternative.

Each fold writes protocol.json, manifest.json, model checkpoints, per-image NPZ caches indexed by manifest position, gate.joblib, report.json, live.json and dense.json. Only load your own trusted joblib files. report.json is indexed by integer k, with actual fraction and pooled scores in [0,1]. Action order is coarse, free, context, uniform, horizontally half-shifted context (shuffled). Full uniform and shifted controls use the context network. Compare fixed and offline_shared entropy vs iou_oracle for the same refiner at each k. The interaction is shared oracle minus fixed oracle minus shared entropy plus fixed entropy. Pixel oracle uses unweighted accuracy. Binary IoU uses foreground TP/union with zero for empty union. DeepGlobe averages nonempty class unions, ignoring black labels. Binary oracle maximizes pooled foreground IoU exactly at fixed call count, while multiclass selection greedily recomputes marginal pooled mIoU. Oracles use test labels and cannot be deployed. Compare gate against entropy_gate to isolate action choice from ranking.

live.json times actual fixed routing near 20% and checks aggregate counts against the cache. dense.json evaluates independently trained 1x, 1.5x and 2x models. Timings exclude disk reads and include CPU postprocessing, with one warmup. Calls are matched within routing comparisons. Dense rows are raw measurements, not a matched-FLOP frontier. See OFFICIAL.md for the separate RUE and ISDNet training adapter. For RUE, ISDNet or other implementations, train on the same manifest train IDs, select on val and export full-size zero-based integer class maps as ID.npy. Then run

    python -m selective_seg.score_external runs/inria42/rue /path/to/predictions

Use the same class order as configs. The scorer checks dimensions, labels and test coverage. It cannot verify external training provenance.
