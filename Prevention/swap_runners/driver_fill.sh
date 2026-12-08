#!/bin/bash
cd /data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
BW="ssh -p 2222 deepfake@BLACKWELL_HOST"
CS='$PWD'
run () {  # <이름> <ID_MODE> <TAU>
  local N=$1 M=$2 T=$3
  timeout 1500 ssh -p 2222 deepfake@BLACKWELL_HOST "cd ~/Proactive_Defense/qwen_edit_attack/celeba_study && CUDA_VISIBLE_DEVICES=0 STEPS=200 BSEARCH=3 LAM_VAE=0 LAM_ARC=1.0 LAM_NET=0 ID_MODE=$M IRSE_CKPT=/tmp/irse101.tar TAU_VAE=0.10 TAU_ARC=$T EOT_K=4 EOT_MIN=0.25 SRC_DIR=/tmp/idonly/src MASK_DIR=\$PWD/masks_celebahq OUT_DIR=/tmp/idonly/$N ~/Proactive_Defense/envs/protect_image/bin/python attack_ensemble.py" >/tmp/fill_$N.log 2>&1
  echo "$N done"
}
run A2 glint -0.50
run A3 max   -0.50
for N in A1 A2 A3; do
  mkdir -p /data2/deepfake/idonly/$N
  rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:"/tmp/idonly/$N/*" /data2/deepfake/idonly/$N/ 2>/dev/null
done
python3 notify.py "[DeepFake] ArcFace단독 보호본 9/9 완료" "A1/A2/A3 각 3장 완성. 6모델 스왑을 시작합니다."
# 3장 기준으로 스왑 재실행 (skip-existing이라 누락분만 추가)
for N in A1 A2 A3; do
  ./swap6.sh /data2/deepfake/idonly/$N $N
  python3 notify.py "[DeepFake] $N 6모델 스왑 완료" "$(for m in simswap uniface blendswap diffswap diffface instantid; do echo "  $m: $(ls /data2/deepfake/idonly_swaps/${N}_$m/*.png 2>/dev/null|wc -l)/3"; done)"
done
python3 notify.py "[DeepFake] ArcFace단독 테스트 전체 완료" "A1/A2/A3 x 6모델 완료. 지표 집계 준비됨."
