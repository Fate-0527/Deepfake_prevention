#!/bin/bash
set -u
# DiffSwap 결손 11쌍 재생성 (검출 escalation + SCRFD 폴백)
D=/data2/deepfake/DeepFake_Prevention/Prevention/no_prompt_image_edit/DiffSwap
R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
declare -A MISS=( [celebahq]="p038 p042 p053 p074" [vggface2hq]="p006 p017 p028 p033 p056 p057 p067" )
for DS in celebahq vggface2hq; do
  O=/data2/deepfake/main_exp/clean/$DS/diffswap
  cd $D && rm -rf data/portrait_jpg data/portrait && mkdir -p data/portrait_jpg/source data/portrait_jpg/target
  python3 - "$DS" "${MISS[$DS]}" <<'PY'
import csv, sys, os
from PIL import Image
ds, ids = sys.argv[1], sys.argv[2].split()
rows={r['pair_id']:r for r in csv.DictReader(open(f'/data2/deepfake/main_exp/meta/pairs_{ds}.csv'))}
d='/data2/deepfake/DeepFake_Prevention/Prevention/no_prompt_image_edit/DiffSwap'
for pid in ids:
    r=rows[pid]
    Image.open(r['source']).convert('RGB').save(f"{d}/data/portrait_jpg/source/{pid}.jpg")
    Image.open(r['target']).convert('RGB').save(f"{d}/data/portrait_jpg/target/{pid}.jpg")
print('스테이징', len(ids), '쌍')
PY
  export PATH=$HOME/miniforge3/envs/diffswap_env/bin:$PATH
  DIFFSWAP_BBOX_JSON=/tmp/diffswap_bbox_$DS.json DIFFSWAP_PAIRED=1 DIFFSWAP_GPU=0 \
    python pipeline.py > /tmp/dsfill_$DS.log 2>&1
  n=0
  for dd in $D/data/portrait/swap_res_ori/diffswap_0.01/*/; do
    pid=$(basename $dd)
    [ -f "$dd/$pid.png" ] && cp "$dd/$pid.png" $O/$pid.png && n=$((n+1))
  done
  echo "$DS 채움 $n 쌍 -> 총 $(ls $O/*.png 2>/dev/null|wc -l)/100"
  grep -c 'fallback' /tmp/dsfill_$DS.log 2>/dev/null | sed "s/^/  폴백 사용 /"
  cd $R
done
python3 notify.py "[DeepFake] DiffSwap 결손 보충 완료" "$(for d in celebahq vggface2hq; do echo "$d=$(ls /data2/deepfake/main_exp/clean/$d/diffswap/*.png 2>/dev/null|wc -l)/100"; done)"
echo DIFFSWAP_FILL_DONE
