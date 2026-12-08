#!/bin/bash
# Stage3 실패분 단계적 재시도: 예산을 키워가며 제약 충족까지 밀어붙임
cd /data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
BW="ssh -p 2222 deepfake@BLACKWELL_HOST"
CS='~/Proactive_Defense/qwen_edit_attack/celeba_study'
PY='~/Proactive_Defense/envs/protect_image/bin/python'

# 본 실행 종료 대기
while ! grep -q STAGE3_OURS_DONE /tmp/s3_ours_driver.log 2>/dev/null; do sleep 300; done
python3 notify.py "[DeepFake] Stage3 본 실행 완료 → 실패분 재시도 시작" "제약 미달 이미지를 예산을 늘려 재처리합니다."

# 실패 목록 뽑기 (원격에서 json 검사)
fails () {  # <데이터셋>
  $BW "cd /tmp/mainexp/protected_raw/$1 && grep -L '\"success\": true' *.json 2>/dev/null | sed 's/.json//' | tr '\n' ' '" 2>/dev/null
}

for D in celebahq vggface2hq; do
  for ROUND in 1 2; do
    F=$(fails $D)
    [ -z "$(echo $F | tr -d ' ')" ] && { echo "$D 라운드$ROUND: 실패 없음"; break; }
    if [ $ROUND -eq 1 ]; then ST=400; BS=4; else ST=800; BS=5; fi
    N=$(echo $F | wc -w)
    echo "$D 라운드$ROUND: $N장 재시도 (STEPS=$ST BSEARCH=$BS) -> $F"
    # 실패분 결과 삭제 (스크립트가 skip 하지 않도록)
    $BW "cd /tmp/mainexp/protected_raw/$D && for s in $F; do rm -f \$s.png \$s.json; done"
    # 재실행 (성공분은 skip 됨)
    $BW "cd $CS && setsid nohup env CUDA_VISIBLE_DEVICES=0 STEPS=$ST BSEARCH=$BS \
        LAM_VAE=1.0 LAM_ARC=1.0 LAM_NET=0 ID_MODE=max3 MERGE=max \
        IRSE_CKPT=/tmp/irse101.tar TAU_VAE=0.10 TAU_ARC=-0.50 EOT_K=4 EOT_MIN=0.25 \
        SRC_DIR=/tmp/mainexp/attack_src/$D MASK_DIR=/tmp/mainexp/masks/$D \
        OUT_DIR=/tmp/mainexp/protected_raw/$D \
        $PY attack_ensemble.py > /tmp/s3_retry_${D}_r${ROUND}.log 2>&1 < /dev/null & echo ok" >/dev/null 2>&1
    # 완료 대기 (장당 최대 30분 여유)
    TOT=$($BW "ls /tmp/mainexp/masks/$D/*.npz | wc -l" 2>/dev/null)
    i=0
    while [ $i -lt $((N*40)) ]; do
      c=$($BW "ls /tmp/mainexp/protected_raw/$D/*.json 2>/dev/null|wc -l" 2>/dev/null)
      [ "${c:-0}" -ge "${TOT:-198}" ] && break
      sleep 300; i=$((i+5))
    done
    LEFT=$(fails $D); LN=$(echo $LEFT | wc -w)
    python3 notify.py "[DeepFake] Stage3 재시도 $D 라운드$ROUND" "$N장 재시도(STEPS=$ST, BSEARCH=$BS) 완료.
남은 실패: $LN장 ${LEFT:-없음}"
  done
done

python3 notify.py "[DeepFake] Stage3 재시도 종료" "$(for D in celebahq vggface2hq; do L=$(fails $D); echo \"$D 최종 실패: ${L:-없음}\"; done)"
echo STAGE3_RETRY_DONE
