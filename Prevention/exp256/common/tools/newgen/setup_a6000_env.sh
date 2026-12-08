#!/usr/bin/env bash
# A6000 에 Blackwell 의 venv_qwen21_flux3 와 동일한 환경을 만든다.
# 기존 환경은 건드리지 않는다. 이름이 같아야 conda activate 구문이 양쪽에서 동일하다.
set -euo pipefail
CONDA=/home/deepfake/miniforge3/condabin/conda
ENV=venv_qwen21_flux3                      # envs_dirs=/data2/cache/pipeline/envs
P=/data2/cache/pipeline/envs/$ENV/bin/python
HERE=$(cd "$(dirname "$0")" && pwd)

echo "[1/4] conda env 생성 (python 3.12.16)"
$CONDA create -n "$ENV" python=3.12.16 -y

echo "[2/4] torch 2.11.0+cu128 / torchvision 0.26.0+cu128 (Blackwell 과 동일)"
$P -m pip install --no-input torch==2.11.0+cu128 torchvision==0.26.0+cu128 \
   --index-url https://download.pytorch.org/whl/cu128

echo "[3/4] 나머지 패키지 (Blackwell freeze 그대로)"
grep -viE "^(torch|torchvision)==" "$HERE/blackwell_qwen21_flux3_freeze.txt" > /tmp/req_rest_$$.txt
$P -m pip install --no-input -r /tmp/req_rest_$$.txt
rm -f /tmp/req_rest_$$.txt

echo "[4/4] 검증"
$P - <<'PY'
import sys, torch, diffusers, transformers
print("python      ", sys.version.split()[0])
print("torch       ", torch.__version__, "cuda", torch.version.cuda)
print("diffusers   ", diffusers.__version__)
print("transformers", transformers.__version__)
print("CUDA 사용가능:", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
print("A6000 sm_86 지원:", "sm_86" in torch.cuda.get_arch_list(), torch.cuda.get_arch_list())
from diffusers import QwenImage21Pipeline
from diffusers.modular_pipelines import Flux3DistilledModularPipeline
print("QwenImage21Pipeline / Flux3DistilledModularPipeline 임포트 OK")
PY
echo "완료: conda activate $ENV"
