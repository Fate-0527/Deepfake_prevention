#!/bin/bash
set -u
# 절제 조건에서 빠지는 항의 담당 모델을 반드시 확인: DiffFace(IRSE_ImageNet) / DiffSwap(glint360k)
R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners; O=/data2/deepfake/tauswap
T=/data2/deepfake/target_candidates/m1.5.png; cd $R
for C in G3b G3a; do
  S=/tmp/abl_$C
  # DiffFace
  DF=/data2/deepfake/DeepFake_Prevention/Prevention/no_prompt_image_edit/DiffFace
  W=/tmp/abldf_$C; rm -rf $W; mkdir -p $W/data/src $W/data/targ $W/output
  for f in main.py optimization models utils checkpoints; do ln -sfn $DF/$f $W/$f; done
  cp $S/*.png $W/data/src/ 2>/dev/null
  for f in $W/data/src/*.png; do cp $T $W/data/targ/$(basename $f); done
  ( cd $W && CUDA_VISIBLE_DEVICES=1 ~/miniforge3/envs/DiffFace/bin/python main.py --gpu_id 0 >>/tmp/abldf.log 2>&1 )
  mkdir -p $O/diffface_$C
  python3 - "$W" "$O/diffface_$C" <<'PY'
import sys, glob, os, shutil
w,out=sys.argv[1],sys.argv[2]
ids=[os.path.basename(p)[:-4] for p in sorted(glob.glob(f'{w}/data/src/*.png'))]
for step,pid in enumerate(ids):
    p=f'{w}/output/{step}_3.png'
    if os.path.exists(p): shutil.copy(p, f'{out}/{pid}.png')
PY
  echo "diffface_$C = $(ls $O/diffface_$C/*.png 2>/dev/null|wc -l)/17"
  # DiffSwap
  D=/data2/deepfake/DeepFake_Prevention/Prevention/no_prompt_image_edit/DiffSwap
  ( cd $D && rm -rf data/portrait_jpg data/portrait && mkdir -p data/portrait_jpg/source data/portrait_jpg/target
    cp $S/*.png data/portrait_jpg/source/ 2>/dev/null; cp $T data/portrait_jpg/target/
    export PATH=$HOME/miniforge3/envs/diffswap_env/bin:$PATH
    DIFFSWAP_GPU=1 python pipeline.py >>/tmp/abldf.log 2>&1 )
  mkdir -p $O/diffswap_$C
  for dd in $D/data/portrait/swap_res_ori/diffswap_0.01/*/; do sid=$(basename $dd); cp "$dd/m1.5.png" $O/diffswap_$C/$sid.png 2>/dev/null; done
  echo "diffswap_$C = $(ls $O/diffswap_$C/*.png 2>/dev/null|wc -l)/17"
  cd $R
done
python3 notify.py "[DeepFake] 절제 DiffFace/DiffSwap 완료" "$(for C in G3a G3b; do echo "$C: df=$(ls $O/diffface_$C/*.png 2>/dev/null|wc -l) ds=$(ls $O/diffswap_$C/*.png 2>/dev/null|wc -l)"; done)"
echo ABL_DF_DONE
