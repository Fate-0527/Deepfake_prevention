#!/bin/bash
# A2 — 256 × DiffSwap × 9조건 × 200장 (GPU1, 조건별 독립 작업 디렉터리, 원본 저장소 data/ 는 건드리지 않음)
# 원본 그대로: pipeline.py(쌍 모드 DIFFSWAP_PAIRED=1), face_swap.sh, 모델·체크포인트.
# 변경 1가지: tests/faceswap_portrait.py 를 dfs_seed/ 복사본으로 — 표본별 고정 잡음(_PerSampleRNG).
#   검증: 같은 3쌍 2회 실행 차 0. 소스는 PNG 그대로 복사(JPEG 변환 금지 — 섭동 손상).
# 주의(upstream 동작): 얼굴 임베더가 z_src = roll(z,1,0) 로 배치 이웃의 '타깃' 잠재를 쓴다.
#   데이터셋(정렬된 공통 쌍)이 조건 간 같으면 이웃·잡음이 같아 비교가 유효 → 조건별 쌍 수를 기록·경고한다.
set -u
E=/data2/deepfake/exp256; A2=$E/runs/a2_256diff
D=/data2/deepfake/DeepFake_Prevention/Prevention/no_prompt_image_edit/DiffSwap
CONDS="clean o800e8 fs8 fs12 dfrap init anti o800e12 o200e8"; G=${1:-1}
cnt () { ls "$1"/*.png 2>/dev/null | wc -l; }
srcdir () { [ "$1" = clean ] && echo "$E/src256/celeba" || echo "$E/prot/celeba/$1"; }
t0=$(date +%s)
for c in $CONDS; do
  O=$A2/swaps/diffswap/$c; mkdir -p $O
  [ "$(cnt $O)" -ge 200 ] && { echo "[diffswap/$c] 완료됨 — 건너뜀"; continue; }
  ts=$(date +%s); W=$A2/work_dfs/$c; rm -rf $W
  mkdir -p $W/tests $W/data/portrait_jpg/source $W/data/portrait_jpg/target
  for f in checkpoints configs data_preprocessing fill_mtcnn_scrfd.py ldm pipeline.py src utils; do ln -s $D/$f $W/$f; done
  ln -s $D/tests/face_swap.sh $W/tests/face_swap.sh; cp $A2/dfs_seed/faceswap_portrait.py $W/tests/faceswap_portrait.py
  SD=$(srcdir $c)
  tail -n +2 $A2/pairs.csv | tr -d '\r' | while IFS=, read -r pid s t; do
    cp "$SD/$pid.png" $W/data/portrait_jpg/source/$pid.png; cp "$t" $W/data/portrait_jpg/target/$pid.png; done
  ( cd $W && export PATH=$HOME/miniforge3/envs/diffswap_env/bin:$PATH && \
    DIFFSWAP_PAIRED=1 DIFFSWAP_GPU=$G DIFFSWAP_SEED=0 DIFFSWAP_MTCNN_FILL_PY=$HOME/miniforge3/envs/blendface/bin/python \
    python pipeline.py > $A2/logs/diffswap_$c.log 2>&1 )
  for dd in $W/data/portrait/swap_res_ori/diffswap_0.01/*/; do
    pid=$(basename $dd); [ -f "$dd/$pid.png" ] && cp "$dd/$pid.png" $O/$pid.png; done
  np=$(grep -o "\[paired\] 1:1 페어 [0-9]*쌍" $A2/logs/diffswap_$c.log | tail -1)
  echo "[diffswap/$c] $(cnt $O)/200장  $(( $(date +%s)-ts ))초  ${np:-쌍수 기록없음}"
  [ "$(cnt $O)" -lt 200 ] && echo "  ⚠ diffswap/$c 200 미만 — 데이터셋이 달라 이웃·잡음 정합 깨짐, 확인 필요"
done
echo "[diffswap] 전체 완료 $(( ($(date +%s)-t0)/60 ))분"
{ echo "A2 — DiffSwap 스왑 완료"; echo; for c in $CONDS; do printf "  %-9s %3d/200\n" "$c" "$(cnt $A2/swaps/diffswap/$c)"; done; } | \
  PYTHONNOUSERSITE=1 $HOME/miniforge3/envs/instantid/bin/python $E/tools/notify_mail_attach.py "[exp256] A2 diffswap 스왑 완료" - >> $A2/logs/mail.log 2>&1
