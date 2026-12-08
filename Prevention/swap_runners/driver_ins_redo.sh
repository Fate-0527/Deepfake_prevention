#!/bin/bash
set -u
# inswapper 블렌딩 수정본으로 전 조건 재생성
R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners; cd $R
export CUDA_VISIBLE_DEVICES=1
mk () { # $1=태그 $2=소스루트
  local S=/tmp/insrc_$1; rm -rf $S; mkdir -p $S
  while read i; do cp $2/$i.png $S/ 2>/dev/null; done < /tmp/common17.txt
  python3 - "$S" "$1" <<'PY'
import csv,sys,os
s,t=sys.argv[1],sys.argv[2]
ids=[l.strip() for l in open('/tmp/common17.txt') if l.strip()]
with open(f'/tmp/ins_{t}.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['pair_id','source','target'])
    for i in ids:
        if os.path.exists(f'{s}/{i}.png'):
            w.writerow([i,f'{s}/{i}.png','/data2/deepfake/target_candidates/m1.5.png'])
PY
  local O=/data2/deepfake/tauswap/inswapper_$1
  mv $O ${O}_oldblend 2>/dev/null
  PAIRS_CSV=/tmp/ins_$1.csv OUT=$O ~/miniforge3/envs/instantid/bin/python swap_inswapper_pair.py >>/tmp/insredo.log 2>&1
  echo "  inswapper_$1 = $(ls $O/*.png 2>/dev/null|wc -l)/17"
}
echo "[단일타겟 조건]"
mk R11 /data2/deepfake/lam/R11
mk G2  /data2/deepfake/enc2/G2
mk G3a /data2/deepfake/abl/G3a
mk G3b /data2/deepfake/abl/G3b
mk G4  /data2/deepfake/enc4/G4
echo "[본 실험 clean]"
for D in celebahq vggface2hq; do
  O=/data2/deepfake/main_exp/clean/$D/inswapper
  mv $O ${O}_oldblend 2>/dev/null
  PAIRS_CSV=/data2/deepfake/main_exp/meta/pairs_$D.csv OUT=$O \
    ~/miniforge3/envs/instantid/bin/python swap_inswapper_pair.py >>/tmp/insredo.log 2>&1
  echo "  $D = $(ls $O/*.png 2>/dev/null|wc -l)/100"
done
python3 notify.py "[DeepFake] inswapper 블렌딩 수정 재생성 완료" "공식 INSwapper 블렌딩(침식+비례 블러) 적용. 사각 경계선 제거."
echo INS_REDO_DONE
