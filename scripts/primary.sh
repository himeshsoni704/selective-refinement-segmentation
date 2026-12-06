#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=runs/primary
mkdir -p "$root"
exec 9>"$root/lock"
flock -n 9 || exit 0
: "${INRIA:?}" "${DG:?}" "${STDC:?}"
legacy=${LEGACY:-$PWD/runs/mmcv-env/bin/python}
for seed in 11 23 37; do
 for ds in inria deepglobe; do
  data=$INRIA
  if [[ $ds == deepglobe ]]; then data=$DG; fi
  out=$root/$ds/$seed
  f=$out/rue
  python -u -m selective_seg.context_study --seed "$seed" --split-seed 42 --dataset "$ds" --data "$data" --fold rue --out "$out" --plan
  for mode in smoke gate full; do
   [[ -f $f/$mode.complete ]] && continue
   echo "$(date) $ds $seed $mode"
   base=(python -u -m selective_seg.official "$f" --legacy "$legacy" --stdc "$STDC")
   case $mode in
    smoke) "${base[@]}" --smoke ;;
    gate) python -u -m selective_seg.context_study --seed "$seed" --split-seed 42 --dataset "$ds" --data "$data" --fold rue --out "$out" ;;
    full) "${base[@]}" ;;
   esac
   touch "$f/$mode.complete"
  done
  python -m selective_seg.primary
 done
done

# Reuse completed folds after all primary comparisons have been saved.
for fold in runs/primary/{inria,deepglobe}/{11,23,37}/rue runs/full-inria-s42/*; do
  [[ -f "$fold/gate.joblib" && ! -f "$fold/verification/complete" ]] || continue
  python -u -m selective_seg.verify "$fold"
  touch "$fold/verification/complete"
done
