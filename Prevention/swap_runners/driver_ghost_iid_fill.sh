#!/bin/bash
set -u
R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners; cd $R
O=/data2/deepfake/tauswap
IID=/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap
IIDPY=/data2/cache/pipeline/envs/instantid_official/bin/python
# 1) Ghost: 단일 인코더 3조건
for C in E_IRSE E_G360 E_R50; do
  S=/data2/deepfake/enc_single/$C; [ -d /data2/deepfake/rerun/$C ] && S=/data2/deepfake/rerun/$C
  python3 - "$S" "$C" <<'PY'
import csv,sys,os
s,c=sys.argv[1],sys.argv[2]
ids=[l.strip() for l in open('/tmp/common17.txt') if l.strip()]
with open(f'/tmp/gh_{c}.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['pair_id','source','target'])
    for i in ids:
        if os.path.exists(f'{s}/{i}.png'): w.writerow([i,f'{s}/{i}.png','/data2/deepfake/target_candidates/m1.5.png'])
PY
  CUDA_VISIBLE_DEVICES=0 PAIRS_CSV=/tmp/gh_$C.csv OUT=$O/ghost_$C ~/miniforge3/envs/simswap/bin/python swap_ghost_pair.py >>/tmp/ghfill.log 2>&1
  echo "ghost_$C = $(ls $O/ghost_$C/*.png 2>/dev/null|wc -l)/17"
done
# 2) InstantID: G3b 기준점
python3 - <<'PY'
import csv,os
ids=[l.strip() for l in open('/tmp/common17.txt') if l.strip()]
with open('/tmp/iid_g3b.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['pair_id','source','target'])
    for i in ids:
        p=f'/data2/deepfake/abl/G3b/{i}.png'
        if os.path.exists(p): w.writerow([i,p,'/data2/deepfake/target_candidates/m1.5.png'])
PY
( cd $IID && PYTHONNOUSERSITE=1 PAIRS_CSV=/tmp/iid_g3b.csv OUT=$O/instantid_G3b CUDA_VISIBLE_DEVICES=1 \
    $IIDPY $R/swap_instantid_pair.py >>/tmp/ghfill.log 2>&1 )
echo "instantid_G3b = $(ls $O/instantid_G3b/*.png 2>/dev/null|wc -l)/17"
python3 notify.py "[DeepFake] Ghost/InstantID 보충 완료" "$(for C in E_IRSE E_G360 E_R50; do echo -n "ghost_$C=$(ls $O/ghost_$C/*.png 2>/dev/null|wc -l) "; done; echo; echo "instantid_G3b=$(ls $O/instantid_G3b/*.png 2>/dev/null|wc -l)")"
echo GH_IID_FILL_DONE
