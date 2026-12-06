# Training the official implementations

The adapter calls unmodified upstream tools/train.py and tools/test.py from [RUE](https://github.com/Qinrong-NKU/RUE/tree/ccbfce227bee663b18b10c72132739b7b8747908) and [ISDNet](https://github.com/cedricgsh/ISDNet/tree/7341335677fd6201457b321e1e6368feb7ad647e). Both ship configs named isdnet. Their local mmseg packages differ. Git and Linux symlinks are required. Use the repository root and your current CUDA study environment.

1. Install the study with `python -m pip install -e '.[study,test]'`. Use Conda and `bash scripts/setup_official.sh` for a separate Python 3.8 legacy interpreter. This is a proposed compatibility stack (CUDA 11.3, torch 1.10, mmcv-full 1.3.18), distinct from the authors' torch 1.6 environment. It needs a compatible GPU and driver. Alternatively set LEGACY to a working legacy Python executable. Do not install a separate mmseg package.
2. Obtain the trusted ImageNet STDCNet813M_73.91.tar initialization from [STDC-Seg](https://github.com/MichaelFan01/STDC-Seg). Both releases load that exact filename and expect a state_dict. Do not substitute a trained segmentation checkpoint. The adapter links it and records SHA-256. ResNet18 weights download separately.
3. Export INRIA, DG and STDC as absolute paths. Run `SMOKE_ONLY=1 bash scripts/run_official.sh` for two training steps per model and dataset plus upstream validation and test export. Smoke uses separate artifacts and the full-size images. Review logs for missing keys or shape errors. Run `bash scripts/run_official.sh` for the full sequence. Repeat to resume from latest upstream checkpoints. Never share a running directory between jobs.

For an existing fold replace FOLD with e.g. runs/inria-rue/rue. Only prepare the files with

    python -m selective_seg.official FOLD --prepare

Then run after the gate study finishes

    python -m selective_seg.official FOLD --legacy "$PWD/runs/mmcv-env/bin/python" --stdc "$STDC"

Use --model rue or --model isdnet for one model. Use --smoke for an isolated short run. Training defaults to one distributed GPU with the upstream samples per GPU. Keep the GPU count fixed on resume. Official Inria trains 40k iterations and DeepGlobe 80k per model. The full runner creates fresh runs/official-study directories. To reuse an existing trained fold use the direct command. Allow space for checkpoints, staged masks, prediction arrays and temporary test outputs.

## Interpretation

- See CONTEXT_STUDY.md for split counts. The runner matches RUE outer sizes with seeded membership. For exact membership supply the original manifest to the study with --fold published, then use the direct command. No selector or test image goes into segmenter training. Both baselines use the last iteration, while the gate study selects segmenter checkpoints on validation. Document this distinction.
- Generated configs inherit the upstream schedules and model definitions. They override dataset paths, set explicit ordered split files and use LoadAnnotations for pre-indexed masks. RUE's topk module is resolved via PYTHONPATH. RUE's default test head selects 400/400 patches. These are full-model accuracy references. Do not claim equal compute or latency. The legacy stack and GPU training are unverified until the smoke test succeeds.
- Each FOLD/official/{rue,isdnet}/scores.json reports pooled IoU, gate minus baseline near 20% fixed calls, and a paired image-bootstrap 95% interval (10,000 replicates). paired.npz saves per-image confusion matrices and IDs. Inria uses foreground IoU. DeepGlobe preserves seven-class training, excludes unknown truth, and penalizes unknown predictions on labeled ground. This differs from seven-class upstream mIoU. A native six-class retraining would be a separate ablation.
- Intervals are exploratory, conditional on trained weights and sampled images. For a paper, preregister comparisons, repeat at multiple seeds and evaluate held-out cities separately. Do not pool repeated observations as independent samples. Measure wall time, memory and FLOPs on identical hardware before making efficiency claims. Cite both upstream works.

## Three-seed primary study
After setup above, activate the study environment, export the three absolute paths and run bash scripts/install_primary.sh. Enable linger with loginctl enable-linger "$USER" for unattended boot. Monitor with journalctl --user -u seg-primary -f. Stop with systemctl --user stop seg-primary. Do not run the legacy launcher on the same GPU concurrently. Recovery uses stage flags and existing checkpoints. Four starts per hour are allowed. After fixing a persistent error use systemctl --user reset-failed seg-primary and systemctl --user start seg-primary.

runs/primary/summary.{csv,json} updates after each completed dataset and seed. Split 42 is fixed across seeds 11,23,37. Curves use actual tile fractions. Live gate timing at approximately 20% includes sample loading and routing, excludes scoring. Actions are skip, free, context. Correction and damage denominators are initially wrong and initially correct pixels respectively. City rows are mixed-split subgroups. For unseen-city experiments use the separate Inria --fold all study. Paired rows average seed-specific pooled IoU differences, resampling the same images across seeds 10,000 times. Intervals condition on trained models. Two-sided centered bootstrap p-values receive Holm adjustment after all four comparisons finish. Official model speed and memory are not measured.
