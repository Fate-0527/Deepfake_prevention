#!/bin/bash
# G4: IR-SE-101(2전처리) + glint360k_r100 + w600k_r50 = 항 4개, 가중치 3개
cd /data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
BW="timeout 120 ssh -o ConnectTimeout=20 -p 2222 deepfake@BLACKWELL_HOST"
CS='~/Proactive_Defense/qwen_edit_attack/celeba_study'
PY='~/Proactive_Defense/envs/protect_image/bin/python'

# Blackwell GPU 여유 대기 (40GB 이상 확보 시 시작)
while true; do
  free=$($BW 'nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits' 2>/dev/null)
  [ "${free:-0}" -ge 40000 ] && break
  sleep 600
done
python3 notify.py "[DeepFake] G4 시작 - GPU 확보" "Blackwell 여유 ${free}MiB 확보. 4항 구성 공격을 시작합니다.
 IR-SE-101 x2전처리 (SimSwap용 [-1,1] / DiffFace용 ImageNet)
 + glint360k_r100 (정렬+bicubic+[-1,1], 수정본)
 + w600k_r50"

$BW "cd $CS && rm -rf /tmp/enc4 && mkdir -p /tmp/enc4 && setsid nohup env CUDA_VISIBLE_DEVICES=0 \
  STEPS=200 BSEARCH=3 LAM_VAE=1.0 LAM_ARC=1.0 LAM_NET=0 ID_MODE=irse2_g360_r50 MERGE=max \
  IRSE_CKPT=/tmp/irse101.tar R50_ONNX=/tmp/arcface_w600k_r50.onnx TAU_VAE=0.10 TAU_ARC=-0.50 \
  EOT_K=4 EOT_MIN=0.25 SRC_DIR=/tmp/idonly20/src MASK_DIR=\$PWD/masks_celebahq OUT_DIR=/tmp/enc4/G4 \
  $PY attack_ensemble.py > /tmp/enc4/G4.log 2>&1 < /dev/null & echo ok" >/dev/null 2>&1

while true; do
  n=$($BW 'ls /tmp/enc4/G4/*.json 2>/dev/null|wc -l' 2>/dev/null)
  [ "${n:-0}" -ge 20 ] && break
  sleep 300
done
mkdir -p /data2/deepfake/enc4/G4
rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:"/tmp/enc4/G4/*" /data2/deepfake/enc4/G4/ 2>/dev/null
python3 notify.py "[DeepFake] G4 공격 완료" "보호본 $(ls /data2/deepfake/enc4/G4/*.png 2>/dev/null|wc -l)장 생성.
$($BW 'grep "^\[img" /tmp/enc4/G4.log | tail -3' 2>/dev/null)

스왑 단계로 넘어갑니다."
echo G4_ATTACK_DONE
