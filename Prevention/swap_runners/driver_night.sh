#!/bin/bash
# 밤샘: SimSwap·DiffFace 를 R11/G2/G4 3조건에 대해 스왑 (주 타깃 공백 메우기)
set -u
R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
O=/data2/deepfake/tauswap
T=/data2/deepfake/target_candidates/m1.5.png
cd $R
declare -A SRCD=( [R11]=/data2/deepfake/lam/R11 [G2]=/data2/deepfake/enc2/G2 [G4]=/data2/deepfake/enc4/G4 )

for C in G4 R11 G2; do
  S=/tmp/night_$C; rm -rf $S; mkdir -p $S
  while read i; do cp ${SRCD[$C]}/$i.png $S/ 2>/dev/null; done < /tmp/common17.txt
  # 페어 CSV (보호본 -> m1.5)
  python3 - "$S" "$C" <<'PY'
import csv, sys, os
s,c=sys.argv[1],sys.argv[2]
ids=[l.strip() for l in open('/tmp/common17.txt') if l.strip()]
with open(f'/tmp/night_{c}.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['pair_id','source','target'])
    for i in ids:
        if os.path.exists(f'{s}/{i}.png'):
            w.writerow([i, f'{s}/{i}.png', '/data2/deepfake/target_candidates/m1.5.png'])
PY
  # SimSwap (빠름)
  PAIRS_CSV=/tmp/night_$C.csv OUT=$O/simswap_$C CUDA_VISIBLE_DEVICES=1 \
    ~/miniforge3/envs/simswap/bin/python swap_simswap_pair.py >>/tmp/night.log 2>&1
  echo "$C simswap=$(ls $O/simswap_$C/*.png 2>/dev/null|wc -l)"
  python3 notify.py "[DeepFake] 밤샘 SimSwap/$C 완료" "SimSwap $C: $(ls $O/simswap_$C/*.png 2>/dev/null|wc -l)/17"

  # DiffFace (느림 ~4분/장)
  DF=/data2/deepfake/DeepFake_Prevention/Prevention/no_prompt_image_edit/DiffFace
  W=/tmp/nightdf_$C; rm -rf $W; mkdir -p $W/data/src $W/data/targ $W/output
  for f in main.py optimization models utils checkpoints; do ln -sfn $DF/$f $W/$f; done
  cp $S/*.png $W/data/src/ 2>/dev/null
  for f in $W/data/src/*.png; do cp $T $W/data/targ/$(basename $f); done
  cd $W && CUDA_VISIBLE_DEVICES=1 ~/miniforge3/envs/DiffFace/bin/python main.py --gpu_id 0 >>/tmp/night.log 2>&1
  mkdir -p $O/diffface_$C
  python3 - "$W" "$O/diffface_$C" <<'PY'
import sys, glob, os, shutil
w,out=sys.argv[1],sys.argv[2]
ids=[os.path.basename(p)[:-4] for p in sorted(glob.glob(f'{w}/data/src/*.png'))]
for step,pid in enumerate(ids):
    p=f'{w}/output/{step}_3.png'
    if os.path.exists(p): shutil.copy(p, f'{out}/{pid}.png')
PY
  cd $R
  echo "$C diffface=$(ls $O/diffface_$C/*.png 2>/dev/null|wc -l)"
  python3 notify.py "[DeepFake] 밤샘 DiffFace/$C 완료" "DiffFace $C: $(ls $O/diffface_$C/*.png 2>/dev/null|wc -l)/17

진행: $(for c in G4 R11 G2; do echo -n \"$c(ss=$(ls $O/simswap_$c/*.png 2>/dev/null|wc -l) df=$(ls $O/diffface_$c/*.png 2>/dev/null|wc -l)) \"; done)"
done
python3 notify.py "[DeepFake] 밤샘 스왑 전량 완료" "$(for c in G4 R11 G2; do echo \"$c: simswap=$(ls $O/simswap_$c/*.png 2>/dev/null|wc -l) diffface=$(ls $O/diffface_$c/*.png 2>/dev/null|wc -l)\"; done)

집계 준비 완료."
echo NIGHT_DONE
