#!/bin/bash
# Stage3 우리 방어: 확정 손실함수로 소스 198장 보호 (Blackwell)
# λ_vae:λ_id = 1:1, τ_vae=0.10, τ_arc=-0.50, ID=max3
cd /data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
BW="ssh -p 2222 deepfake@BLACKWELL_HOST"
CS='~/Proactive_Defense/qwen_edit_attack/celeba_study'
PY='~/Proactive_Defense/envs/protect_image/bin/python'

# Stage2 종료 대기 (Blackwell GPU 해제)
while true; do
  n=$($BW 'ls /tmp/mainexp/clean/vggface2hq/qwen2509/*.png 2>/dev/null|wc -l' 2>/dev/null)
  [ "${n:-0}" -ge 100 ] && break
  sleep 300
done
python3 notify.py "[DeepFake] Stage2 완료 → Stage3 우리 방어 시작" "Stage2 clean 합성 2,000회가 끝났습니다.
확정 손실함수(λ 1:1, 3인코더 max, τ_vae 0.10 / τ_arc -0.50)로 보호본 198장 생성을 시작합니다.
예상 20시간."

for D in celebahq vggface2hq; do
  N=$($BW "ls /tmp/mainexp/masks/$D/*.npz | wc -l" 2>/dev/null)
  $BW "cd $CS && CUDA_VISIBLE_DEVICES=0 STEPS=200 BSEARCH=3 \
      LAM_VAE=1.0 LAM_ARC=1.0 LAM_NET=0 ID_MODE=max3 MERGE=max \
      IRSE_CKPT=/tmp/irse101.tar TAU_VAE=0.10 TAU_ARC=-0.50 EOT_K=4 EOT_MIN=0.25 \
      SRC_DIR=/tmp/mainexp/attack_src/$D MASK_DIR=/tmp/mainexp/masks/$D \
      OUT_DIR=/tmp/mainexp/protected_raw/$D \
      nohup $PY attack_ensemble.py > /tmp/s3_ours_$D.log 2>&1 &" >/dev/null 2>&1
  i=0; c=0
  while [ $i -lt 900 ]; do
    c=$($BW "ls /tmp/mainexp/protected_raw/$D/*.json 2>/dev/null|wc -l" 2>/dev/null); c=${c:-0}
    [ "$c" -ge "$N" ] && break
    sleep 600; i=$((i+10))
  done
  python3 notify.py "[DeepFake] Stage3 Ours / $D ($c/$N)" "우리 방어 $D 보호본 $c/$N 생성

$($BW "grep -c 'succ=True' /tmp/s3_ours_$D.log" 2>/dev/null) 장 성공
$($BW "tail -3 /tmp/s3_ours_$D.log" 2>/dev/null)"
done
python3 notify.py "[DeepFake] Stage3 우리 방어 생성 완료" "회수 및 원본 해상도 복원을 진행합니다."
echo STAGE3_OURS_DONE
