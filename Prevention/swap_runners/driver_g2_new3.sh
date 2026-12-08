#!/bin/bash
set -u
R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners; O=/data2/deepfake/tauswap; cd $R
S=/tmp/g2src; rm -rf $S; mkdir -p $S
while read i; do cp /data2/deepfake/enc2/G2/$i.png $S/ 2>/dev/null; done < /tmp/common17.txt
python3 - <<'PY'
import csv, os
ids=[l.strip() for l in open('/tmp/common17.txt') if l.strip()]
with open('/tmp/g2.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['pair_id','source','target'])
    for i in ids:
        if os.path.exists(f'/tmp/g2src/{i}.png'):
            w.writerow([i,f'/tmp/g2src/{i}.png','/data2/deepfake/target_candidates/m1.5.png'])
PY
echo "소스 $(ls $S/*.png|wc -l)장"
export CUDA_VISIBLE_DEVICES=1
PAIRS_CSV=/tmp/g2.csv OUT=$O/inswapper_G2 ~/miniforge3/envs/instantid/bin/python swap_inswapper_pair.py >>/tmp/g2n.log 2>&1
echo "inswapper_G2 = $(ls $O/inswapper_G2/*.png 2>/dev/null|wc -l)/17"
PAIRS_CSV=/tmp/g2.csv OUT=$O/ipadapter_G2 ~/miniforge3/envs/ip-adapter/bin/python swap_ipadapter_pair.py >>/tmp/g2n.log 2>&1
echo "ipadapter_G2 = $(ls $O/ipadapter_G2/*.png 2>/dev/null|wc -l)/17"
cd /data2/deepfake/DeepFake_Prevention/Prevention/Face-Adapter
rm -rf /tmp/fa_o_G2
timeout 2400 ~/miniforge3/envs/ip-adapter/bin/python infer.py -s /tmp/g2src -t /tmp/fa_tgt -o /tmp/fa_o_G2 >/tmp/fa_G2.log 2>&1
D=$O/faceadapter_G2; rm -rf $D; mkdir -p $D; cp /tmp/fa_o_G2/swap/*.png $D/ 2>/dev/null
echo "faceadapter_G2 = $(ls $D/*.png 2>/dev/null|wc -l)/17"
cd $R && python3 notify.py "[DeepFake] G2 신규3종 완료" "2항 vs 4항 절제실험 데이터 확보"
echo G2_NEW3_DONE
