#!/usr/bin/env bash
set -euo pipefail
: "${INRIA:?Set INRIA to labeled Inria training directory}"
: "${DG:?Set DG to labeled DeepGlobe directory}"
: "${STDC:?Set STDC to STDCNet813M_73.91.tar}"
legacy="${LEGACY:-$PWD/runs/mmcv-env/bin/python}"
[[ -f "$STDC" && -x "$legacy" ]] || { echo "Check STDC and LEGACY"; exit 1; }
for ds in inria deepglobe; do
  data="$INRIA"
  if [[ "$ds" == deepglobe ]]; then data="$DG"; fi
  out="runs/official-study/$ds"
  study=(python -u -m selective_seg.context_study --dataset "$ds" --data "$data" --fold rue --out "$out")
  baseline=(python -u -m selective_seg.official "$out/rue" --legacy "$legacy" --stdc "$STDC")
  "${study[@]}" --plan
  "${baseline[@]}" --smoke
  if [[ "${SMOKE_ONLY:-0}" != 1 ]]; then
    "${study[@]}"
    "${baseline[@]}"
  fi
done
