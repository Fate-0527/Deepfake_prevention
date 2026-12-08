#!/bin/bash
set -u
R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
O=/data2/deepfake/tauswap
cd $R
S=/tmp/r11src; rm -rf $S; mkdir -p $S
while read i; do cp /data2/deepfake/lam/R11/$i.png $S/ 2>/dev/null; done < /tmp/common17.txt
python3 - <<'PY'
import csv, os
ids=[l.strip() for l in open('/tmp/common17.txt') if l.strip()]
with open('/tmp/r11.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['pair_id','source','target'])
    for i in ids:
        if os.path.exists(f'/tmp/r11src/{i}.png'):
            w.writerow([i, f'/tmp/r11src/{i}.png', '/data2/deepfake/target_candidates/m1.5.png'])
PY
echo "소스 $(ls $S/*.png|wc -l)장"

# 팀원 작업 보호: 여유 큰 GPU1 사용 + 캐시 상한
export CUDA_VISIBLE_DEVICES=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256

PAIRS_CSV=/tmp/r11.csv OUT=$O/inswapper_R11 \
  ~/miniforge3/envs/instantid/bin/python swap_inswapper_pair.py >>/tmp/r11.log 2>&1
echo "inswapper_R11 = $(ls $O/inswapper_R11/*.png 2>/dev/null|wc -l)/17"

PAIRS_CSV=/tmp/r11.csv OUT=$O/ipadapter_R11 \
  ~/miniforge3/envs/ip-adapter/bin/python swap_ipadapter_pair.py >>/tmp/r11.log 2>&1
echo "ipadapter_R11 = $(ls $O/ipadapter_R11/*.png 2>/dev/null|wc -l)/17"

python3 notify.py "[DeepFake] R11 커버리지 검증 완료" "inswapper_R11=$(ls $O/inswapper_R11/*.png 2>/dev/null|wc -l)/17
ipadapter_R11=$(ls $O/ipadapter_R11/*.png 2>/dev/null|wc -l)/17
w600k_r50 추가 효과(G4 vs R11) 판정 가능."
echo R11_INS_IPA_DONE
