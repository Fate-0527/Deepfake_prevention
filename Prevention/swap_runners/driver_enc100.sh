#!/bin/bash
# 인코더 검정 N=100: 중간 스왑 + 08:00 중간판정 + 최종 집계
cd /data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
BW="timeout 120 ssh -o ConnectTimeout=20 -p 2222 deepfake@BLACKWELL_HOST"
MODELS="simswap uniface blendswap diffswap instantid"

cnt () { $BW "ls /tmp/enc/$1/*.json 2>/dev/null|wc -l" 2>/dev/null; }

# 완료분 회수 + 스왑 (증분: 러너가 기존 출력 건너뜀)
sync_and_swap () {   # <조건>
  local N=$1
  mkdir -p /data2/deepfake/enc100/$N
  rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:"/tmp/enc/$N/*.png" /data2/deepfake/enc100/$N/ 2>/dev/null
  # 페어 CSV를 보호본 기준으로 (SRC_OVERRIDE_DIR 사용)
  local P=/data2/deepfake/main_exp/meta/pairs_celebahq.csv
  local O=/data2/deepfake/enc100/swaps/$N
  mkdir -p $O
  PAIRS_CSV=$P SRC_OVERRIDE_DIR=/data2/deepfake/enc100/$N OUT=$O/simswap CUDA_VISIBLE_DEVICES=1 ~/miniforge3/envs/simswap/bin/python swap_simswap_pair.py >>/tmp/enc_swap.log 2>&1
  PAIRS_CSV=$P SRC_OVERRIDE_DIR=/data2/deepfake/enc100/$N OUT=$O/uniface ~/miniforge3/envs/facefusion/bin/python swap_uniface_pair.py >>/tmp/enc_swap.log 2>&1
  PAIRS_CSV=$P SRC_OVERRIDE_DIR=/data2/deepfake/enc100/$N STAGE=/tmp/encbs_$N /data2/cache/pipeline/envs/instantid_faceswap/bin/python prep_blendswap_pairs.py >>/tmp/enc_swap.log 2>&1
  STAGE=/tmp/encbs_$N OUT=$O/blendswap CUDA_VISIBLE_DEVICES=1 ~/miniforge3/envs/simswap/bin/python swap_blendswap_pair.py >>/tmp/enc_swap.log 2>&1
  cd /data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap
  PAIRS_CSV=$P SRC_OVERRIDE_DIR=/data2/deepfake/enc100/$N OUT=$O/instantid CUDA_VISIBLE_DEVICES=1 ~/miniforge3/envs/instantid/bin/python /data2/deepfake/DeepFake_Prevention/Prevention/swap_runners/swap_instantid_pair.py >>/tmp/enc_swap.log 2>&1
  # DiffSwap
  local D=/data2/deepfake/DeepFake_Prevention/Prevention/no_prompt_image_edit/DiffSwap
  cd $D && rm -rf data/portrait_jpg data/portrait && mkdir -p data/portrait_jpg/source data/portrait_jpg/target
  /data2/cache/pipeline/envs/instantid_faceswap/bin/python - "$P" "$D" "/data2/deepfake/enc100/$N" <<'PY'
import csv, sys, os
from PIL import Image
rows=list(csv.DictReader(open(sys.argv[1]))); d=sys.argv[2]; ov=sys.argv[3]
n=0
for r in rows:
    stem=os.path.splitext(os.path.basename(r['source']))[0]
    src=f"{ov}/{r['pair_id']}.png"
    if not os.path.exists(src): continue
    Image.open(src).convert('RGB').save(f"{d}/data/portrait_jpg/source/{r['pair_id']}.jpg")
    Image.open(r['target']).convert('RGB').save(f"{d}/data/portrait_jpg/target/{r['pair_id']}.jpg")
    n+=1
print('diffswap stage', n)
PY
  export PATH=$HOME/miniforge3/envs/diffswap_env/bin:$PATH
  cd $D && DIFFSWAP_PAIRED=1 DIFFSWAP_GPU=1 python pipeline.py >>/tmp/enc_swap.log 2>&1
  mkdir -p $O/diffswap
  for dd in $D/data/portrait/swap_res_ori/diffswap_0.01/*/; do pid=$(basename $dd); cp "$dd/$pid.png" $O/diffswap/$pid.png 2>/dev/null; done
  cd /data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
  echo -n "$N 스왑: "; for m in $MODELS; do echo -n "$m=$(ls $O/$m/*.png 2>/dev/null|wc -l) "; done; echo
}

# 공격 진행률 기준 중간 스왑 (70장, 90장 도달 시)
for MARK in 70 90; do
  while true; do
    b3=$(cnt B3); b2=$(cnt B2)
    [ "${b3:-0}" -ge "$MARK" ] && [ "${b2:-0}" -ge "$MARK" ] && break
    [ "${b3:-0}" -ge 100 ] && [ "${b2:-0}" -ge 100 ] && break
    sleep 300
  done
  sync_and_swap B3; sync_and_swap B2
  python3 notify.py "[DeepFake] 인코더검정 중간스왑 (${MARK}장 시점)" "공격 B3=$(cnt B3)/100  B2=$(cnt B2)/100
스왑 진행분 반영 완료"
done

# 공격 완료 대기
DEADLINE=$(date -d "today 09:30" +%s)
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  b3=$(cnt B3); b2=$(cnt B2)
  [ "${b3:-0}" -ge 100 ] && [ "${b2:-0}" -ge 100 ] && break
  sleep 300
done
python3 notify.py "[DeepFake] 인코더검정 공격 종료" "B3=$(cnt B3)/100  B2=$(cnt B2)/100 — 최종 스왑 시작"
sync_and_swap B3; sync_and_swap B2
python3 notify.py "[DeepFake] 인코더검정 스왑 완료" "집계를 시작합니다."
echo ENC100_SWAPS_DONE
