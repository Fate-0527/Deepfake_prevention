#!/bin/bash
# ArcFace 단독 커버리지 테스트 A1/A2/A3 (λ_vae=0)
cd /data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
BW="ssh -p 2222 deepfake@BLACKWELL_HOST"
CS='~/Proactive_Defense/qwen_edit_attack/celeba_study'
PY='~/Proactive_Defense/envs/protect_image/bin/python'

run_cond () {   # <이름> <ID_MODE> <TAU_ARC>
  local N=$1 M=$2 T=$3
  timeout 90 $BW "cd $CS && rm -rf /tmp/idonly/$N && CUDA_VISIBLE_DEVICES=0 STEPS=200 BSEARCH=3 \
    LAM_VAE=0 LAM_ARC=1.0 LAM_NET=0 ID_MODE=$M IRSE_CKPT=/tmp/irse101.tar \
    TAU_VAE=0.10 TAU_ARC=$T EOT_K=4 EOT_MIN=0.25 \
    SRC_DIR=/tmp/idonly/src MASK_DIR=$CS/masks_celebahq OUT_DIR=/tmp/idonly/$N \
    nohup $PY attack_ensemble.py > /tmp/idonly/$N.log 2>&1 &" 2>/dev/null
  local i=0 c=0
  while [ $i -lt 60 ]; do
    c=$(timeout 30 $BW "ls /tmp/idonly/$N/*.json 2>/dev/null|wc -l" 2>/dev/null)
    [ "${c:-0}" -ge 3 ] && break; sleep 120; i=$((i+2))
  done
  python3 notify.py "[DeepFake] ArcFace단독 $N 보호본 $c/3" "조건 $N (ID_MODE=$M, TAU_ARC=$T) 보호본 $c/3 생성

$(python3 status.py 2>/dev/null | head -4)"
}

# 소스 3장 준비
timeout 60 $BW "mkdir -p /tmp/idonly/src && cd $CS && i=0; for f in \$(ls sources_celebahq_full/*.png|sort|head -60); do [ \$((i % 20)) -eq 0 ] && cp \$f /tmp/idonly/src/; i=\$((i+1)); done; ls /tmp/idonly/src/*.png|wc -l" 2>/dev/null

run_cond A1 glint 0.10
run_cond A2 glint -0.50
run_cond A3 max   -0.50

# 회수
for N in A1 A2 A3; do
  mkdir -p /data2/deepfake/idonly/$N
  rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:"/tmp/idonly/$N/*" /data2/deepfake/idonly/$N/ 2>/dev/null
done
python3 notify.py "[DeepFake] ArcFace단독 보호본 3조건 완료" "A1/A2/A3 보호본 생성 완료, 6개 모델 스왑을 시작합니다.
A1: glintr100 단독, TAU_ARC=+0.10
A2: glintr100 단독, TAU_ARC=-0.50
A3: max(IR-SE-101, glintr100), TAU_ARC=-0.50

$(python3 status.py 2>/dev/null | head -4)"
