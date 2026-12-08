#!/bin/bash
set -u
# 개별 절제: 3항 중 하나씩만 제거해 각 항의 담당 모델을 수치로 확인한다.
#   NOIRSE = g360_r50   : IRSE101 제거   -> SimSwap / DiffFace 가 무너지는가
#   NOG360 = irse_r50   : glint360k 제거 -> DiffSwap / Face-Adapter 가 무너지는가
# 기준: G3b(irse_g360_r50) = 3항 전부
R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners; cd $R
BW="timeout 120 ssh -o ConnectTimeout=20 -p 2222 deepfake@BLACKWELL_HOST"
CS='~/Proactive_Defense/qwen_edit_attack/celeba_study'
PY='~/Proactive_Defense/envs/protect_image/bin/python'
T=/data2/deepfake/target_candidates/m1.5.png
O=/data2/deepfake/tauswap

attack () { # $1=태그 $2=ID_MODE
  $BW "cd $CS && rm -rf /tmp/as/$1 && mkdir -p /tmp/as/$1 && setsid nohup env CUDA_VISIBLE_DEVICES=0 \
    STEPS=200 BSEARCH=3 LAM_VAE=1.0 LAM_ARC=1.0 LAM_NET=0 ID_MODE=$2 MERGE=max \
    IRSE_CKPT=/tmp/irse101.tar R50_ONNX=/tmp/arcface_w600k_r50.onnx TAU_VAE=0.10 TAU_ARC=-0.50 \
    EOT_K=4 EOT_MIN=0.25 SRC_DIR=/tmp/idonly20/src MASK_DIR=\$PWD/masks_celebahq OUT_DIR=/tmp/as/$1 \
    $PY attack_ensemble.py > /tmp/as/$1.log 2>&1 < /dev/null & echo ok" >/dev/null 2>&1
  local last=-1 stall=0
  while true; do
    local n=$($BW "ls /tmp/as/$1/*.json 2>/dev/null|wc -l" 2>/dev/null); n=${n:-0}
    [ "$n" -ge 20 ] && break
    if [ "$n" = "$last" ]; then stall=$((stall+1)); else stall=0; last=$n; fi
    [ $stall -ge 8 ] && { python3 notify.py "[DeepFake] 개별절제 $1 정체" "json $n/20"; stall=0; }
    sleep 240
  done
  mkdir -p /data2/deepfake/abl/$1
  rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:"/tmp/as/$1/*" /data2/deepfake/abl/$1/ 2>/dev/null
  echo "$1 보호본 $(ls /data2/deepfake/abl/$1/*.png 2>/dev/null|wc -l)"
}

swaps () { # $1=태그
  local C=$1 S=/tmp/assrc_$1
  rm -rf $S; mkdir -p $S
  while read i; do cp /data2/deepfake/abl/$C/$i.png $S/ 2>/dev/null; done < /tmp/common17.txt
  python3 - "$S" "$C" <<'PY'
import csv,sys,os
s,c=sys.argv[1],sys.argv[2]
ids=[l.strip() for l in open('/tmp/common17.txt') if l.strip()]
with open(f'/tmp/as_{c}.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['pair_id','source','target'])
    for i in ids:
        if os.path.exists(f'{s}/{i}.png'):
            w.writerow([i,f'{s}/{i}.png','/data2/deepfake/target_candidates/m1.5.png'])
PY
  export CUDA_VISIBLE_DEVICES=0
  PAIRS_CSV=/tmp/as_$C.csv OUT=$O/simswap_$C   ~/miniforge3/envs/simswap/bin/python swap_simswap_pair.py     >>/tmp/as.log 2>&1
  PAIRS_CSV=/tmp/as_$C.csv OUT=$O/inswapper_$C ~/miniforge3/envs/instantid/bin/python swap_inswapper_pair.py  >>/tmp/as.log 2>&1
  PAIRS_CSV=/tmp/as_$C.csv OUT=$O/ipadapter_$C ~/miniforge3/envs/ip-adapter/bin/python swap_ipadapter_pair.py >>/tmp/as.log 2>&1
  PAIRS_CSV=/tmp/as_$C.csv STAGE=/tmp/asbs_$C ~/miniforge3/envs/blendface/bin/python prep_blendswap_pairs.py  >>/tmp/as.log 2>&1
  STAGE=/tmp/asbs_$C OUT=$O/blendswap_$C ~/miniforge3/envs/blendface/bin/python swap_blendswap_pair.py        >>/tmp/as.log 2>&1
  ( cd /data2/deepfake/DeepFake_Prevention/Prevention/Face-Adapter && rm -rf /tmp/fa_o_$C && \
    CUDA_VISIBLE_DEVICES=0 timeout 2400 ~/miniforge3/envs/ip-adapter/bin/python infer.py -s $S -t /tmp/fa_tgt -o /tmp/fa_o_$C >/tmp/fa_$C.log 2>&1
    D=$O/faceadapter_$C; rm -rf $D; mkdir -p $D; cp /tmp/fa_o_$C/swap/*.png $D/ 2>/dev/null )
  DF=/data2/deepfake/DeepFake_Prevention/Prevention/no_prompt_image_edit/DiffFace
  W=/tmp/asdf_$C; rm -rf $W; mkdir -p $W/data/src $W/data/targ $W/output
  for f in main.py optimization models utils checkpoints; do ln -sfn $DF/$f $W/$f; done
  cp $S/*.png $W/data/src/ 2>/dev/null
  for f in $W/data/src/*.png; do cp $T $W/data/targ/$(basename $f); done
  ( cd $W && CUDA_VISIBLE_DEVICES=0 ~/miniforge3/envs/DiffFace/bin/python main.py --gpu_id 0 >>/tmp/as.log 2>&1 )
  mkdir -p $O/diffface_$C
  python3 - "$W" "$O/diffface_$C" <<'PY'
import sys, glob, os, shutil
w,out=sys.argv[1],sys.argv[2]
ids=[os.path.basename(p)[:-4] for p in sorted(glob.glob(f'{w}/data/src/*.png'))]
for step,pid in enumerate(ids):
    p=f'{w}/output/{step}_3.png'
    if os.path.exists(p): shutil.copy(p, f'{out}/{pid}.png')
PY
  D=/data2/deepfake/DeepFake_Prevention/Prevention/no_prompt_image_edit/DiffSwap
  ( cd $D && rm -rf data/portrait_jpg data/portrait && mkdir -p data/portrait_jpg/source data/portrait_jpg/target
    cp $S/*.png data/portrait_jpg/source/ 2>/dev/null; cp $T data/portrait_jpg/target/
    export PATH=$HOME/miniforge3/envs/diffswap_env/bin:$PATH
    DIFFSWAP_MTCNN_FILL_PY=$HOME/miniforge3/envs/blendface/bin/python DIFFSWAP_GPU=0 python pipeline.py >>/tmp/as.log 2>&1 )
  mkdir -p $O/diffswap_$C
  for dd in $D/data/portrait/swap_res_ori/diffswap_0.01/*/; do sid=$(basename $dd); cp "$dd/m1.5.png" $O/diffswap_$C/$sid.png 2>/dev/null; done
  cd $R
  echo "$C: ss=$(ls $O/simswap_$C/*.png 2>/dev/null|wc -l) df=$(ls $O/diffface_$C/*.png 2>/dev/null|wc -l) ds=$(ls $O/diffswap_$C/*.png 2>/dev/null|wc -l) fa=$(ls $O/faceadapter_$C/*.png 2>/dev/null|wc -l) ins=$(ls $O/inswapper_$C/*.png 2>/dev/null|wc -l) ipa=$(ls $O/ipadapter_$C/*.png 2>/dev/null|wc -l) bs=$(ls $O/blendswap_$C/*.png 2>/dev/null|wc -l)"
}

python3 notify.py "[DeepFake] 개별 절제 시작" "NOIRSE(g360_r50) / NOG360(irse_r50) 두 조건.
각 항의 담당 모델이 실제로 그 항 없이는 못 막히는지 확인합니다."
attack NOIRSE g360_r50 && swaps NOIRSE
attack NOG360 irse_r50 && swaps NOG360
python3 notify.py "[DeepFake] 개별 절제 완료" "NOIRSE / NOG360 공격+스왑 완료. G3b(3항 전부)와 비교 가능."
echo ABL_SINGLE_DONE
