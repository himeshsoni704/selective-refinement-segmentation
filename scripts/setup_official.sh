#!/usr/bin/env bash
set -euo pipefail
# Isolate legacy mmcv from the study environment. Linux x86_64.
prefix="${1:-$PWD/runs/mmcv-env}"
if [[ ! -x "$prefix/bin/python" ]]; then
  conda create -y -p "$prefix" python=3.8 pip
fi
py="$prefix/bin/python"
"$py" -m pip install 'pip<25' 'setuptools<70' wheel 'numpy==1.23.5' 'pillow<10' 'yapf==0.40.1' 'opencv-python==4.8.1.78'
"$py" -m pip install torch==1.10.0+cu113 torchvision==0.11.1+cu113 -f https://download.pytorch.org/whl/torch_stable.html
"$py" -m pip install --only-binary=mmcv-full mmcv-full==1.3.18 -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.10.0/index.html
"$py" -m pip install timm==0.4.12 matplotlib scipy seaborn prettytable packaging
"$py" -m pip freeze > "$prefix/packages.txt"
"$py" - <<'PY'
import mmcv, torch
from mmcv.ops import nms
print(mmcv.__version__,torch.__version__)
assert torch.cuda.is_available(), 'CUDA unavailable'
print(torch.cuda.get_device_name(), torch.ones(1,device='cuda')+1)
PY
