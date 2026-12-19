# Selective refinement for satellite segmentation

Running a segmentation model at full resolution everywhere is wasteful; most
tiles are already right after a coarse pass, and refining the wrong tile can
make it worse. This project asks: **can a model predict, per tile, whether
extra compute will correct more pixels than it damages — before spending it?**

A coarse SegFormer-B0 pass produces probabilities and features. A small MLP
selector scores each tile for three actions — **skip, low refinement, high
refinement** — predicting correction and damage fractions, class confusion,
and expected benefit. Only tiles predicted to gain get refined.

## Pipeline

```mermaid
flowchart LR
    A[Image] --> B[Coarse SegFormer-B0<br/>640 px]
    B --> C[Per-tile descriptor<br/>features + uncertainty + detail]
    C --> D{Selector}
    D -->|skip| E[Keep coarse]
    D -->|low| F[Refine crop at 320]
    D -->|high| G[Refine crop at 640]
    E --> H[Merged mask]
    F --> H
    G --> H
```

## Results (recorded run)

From [`metrics.json`](metrics.json) — DeepGlobe, six classes
(urban, agriculture, rangeland, forest, water, barren), selective mode,
81 images at 2448×2448, SegFormer-B0, RTX 4500 Ada:

| Metric | Value |
|---|---|
| mIoU | **0.6598** |
| Per-class IoU | urban 0.782 · agriculture 0.840 · rangeland 0.348 · forest 0.652 · water 0.772 · barren 0.564 |
| Tile actions | 1,498 skip · 97 low · 430 high |
| Pixels corrected / damaged by refinement | 12.46M / 10.02M of 485M valid |
| Confident coarse errors recovered | 13.4% |
| Median latency | ~1.44 s/image (excludes I/O and model loading) |

The honest reading: refinement corrected more than it damaged overall, but
damage is large enough that routing quality — not refiner capacity — is the
bottleneck, and rangeland remains the weak class. This is one recorded run,
not a benchmark claim; no coarse-only/all-high comparison table is in the
repo yet, and novelty is not claimed.

## What is implemented

- Three independent SegFormer-B0 networks (coarse, low, high) with coarse-
  context conditioning for refiners, plus the MLP selector with
  correction/damage, confusion, and benefit heads.
- Leakage-safe training order: segmenters train on `train`, selector targets
  come from held-out `selector` images, thresholds calibrate on `val`,
  `test` is touched last. Split original images/geographies before tiling.
- Utility-based routing with a damage penalty and optional refinement
  budget; threshold-only and utility-veto ablations via config.
- Optional spectral input with learned class/patch-aware pseudo-colour
  projection (experimental; RGB is the supported starting point).
- Specialist and research extensions: [SPECIALIST.md](SPECIALIST.md),
  [RESEARCH.md](RESEARCH.md), [RUN_SPECIALIST.md](RUN_SPECIALIST.md),
  [VALIDATION.md](VALIDATION.md).

## Run it

Python 3.10+, CUDA PyTorch matched to your GPU
([selector](https://pytorch.org/get-started/locally/)):

```bash
git clone https://github.com/himeshsoni704/selective-refinement-segmentation.git
cd selective-refinement-segmentation
python -m pip install -e '.[test]'
python -m pytest -q
python smoke_test.py --work smoke_work   # synthetic, no downloads
```

Training is staged and must run in order (example: Inria config; DeepGlobe
configs are in `configs/`). You supply a JSON manifest of image/mask paths
with `train`/`selector`/`val`/`test` splits:

```bash
python -m selective_seg.cli validate-data --config configs/inria_rgb.json --manifest data/manifest.json
python -m selective_seg.cli train-coarse  --config configs/inria_rgb.json --manifest data/manifest.json --run runs/inria --device cuda
python -m selective_seg.cli train-low     --config configs/inria_rgb.json --manifest data/manifest.json --run runs/inria --device cuda
python -m selective_seg.cli train-high    --config configs/inria_rgb.json --manifest data/manifest.json --run runs/inria --device cuda
python -m selective_seg.cli cache         --config configs/inria_rgb.json --manifest data/manifest.json --run runs/inria --split selector --device cuda
python -m selective_seg.cli cache         --config configs/inria_rgb.json --manifest data/manifest.json --run runs/inria --split val --device cuda
python -m selective_seg.cli train-selector --config configs/inria_rgb.json --run runs/inria --device cuda
python -m selective_seg.cli calibrate     --config configs/inria_rgb.json --run runs/inria
python -m selective_seg.cli evaluate      --config configs/inria_rgb.json --manifest data/manifest.json --run runs/inria --split test --calibration runs/inria/calibration.json --device cuda
```

First real training run downloads `nvidia/mit-b0` encoder weights. No trained
weights are included in the repo.

## Limitations

- Selector predicts *expected* correction/damage; it cannot know actual
  TP/FP/FN without labels, and routing thresholds are calibrated heuristics,
  not guarantees under geographic shift.
- Correctness-first implementation: CPU descriptor scan and transfers can
  bottleneck latency; profile before claiming speedups.
- Spectral projection is lossy and not physically calibrated; no
  GeoTIFF/georeferencing ingestion.
- Before scientific claims: coarse-only, all-low, all-high, and selector
  ablations, multiple seeds, and bootstrap intervals (not yet automated).

## Repository structure

```text
selective_seg/   package: models, routing, training, evaluation, CLI
configs/         DeepGlobe / Inria / smoke / spectral configs
tests/           pipeline, research, specialist tests
metrics.json     recorded DeepGlobe run (see Results)
smoke_test.py    synthetic end-to-end check
RESEARCH.md · SPECIALIST.md · RUN_SPECIALIST.md · VALIDATION.md
```
