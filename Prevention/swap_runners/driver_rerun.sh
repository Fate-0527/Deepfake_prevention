#!/bin/bash
set -u
# 단일 인코더 절제: 각 인코더를 하나씩만 손실에 넣어 담당/전이 능력을 측정.
# 기준 = G3b(3항 전부). 계획서: PLAN_single_encoder.md
R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners; cd $R
BW="timeout 120 ssh -o ConnectTimeout=20 -p 2222 deepfake@BLACKWELL_HOST"
CS='~/Proactive_Defense/qwen_edit_attack/celeba_study'
PY='~/Proactive_Defense/envs/protect_image/bin/python'
T=/data2/deepfake/target_candidates/m1.5.png
O=/data2/deepfake/tauswap
UP="head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving the hair, eye color, nose structure of Picture 2. copy the direction of the eye, head rotation, micro expressions from Picture 1, high quality, sharp details, 4k.  Describe the expression in Picture 1 and copy it to the new image."

attack () { # $1=태그 $2=ID_MODE
  $BW "cd $CS && rm -rf /tmp/rr/$1 && mkdir -p /tmp/rr/$1 && setsid nohup env CUDA_VISIBLE_DEVICES=0 \
    STEPS=200 BSEARCH=3 LAM_VAE=1.0 LAM_ARC=1.0 LAM_NET=0 ID_MODE=$2 MERGE=max \
    IRSE_CKPT=/tmp/irse101.tar R50_ONNX=/tmp/arcface_w600k_r50.onnx TAU_VAE=0.10 TAU_ARC=-0.50 \
    EOT_K=4 EOT_MIN=0.25 SRC_DIR=/tmp/idonly20/src MASK_DIR=\$PWD/masks_celebahq OUT_DIR=/tmp/rr/$1 \
    $PY attack_ensemble_enc.py > /tmp/rr/$1.log 2>&1 < /dev/null & echo ok" >/dev/null 2>&1
  local last=-1 stall=0
  while true; do
    local n=$($BW "ls /tmp/rr/$1/*.json 2>/dev/null|wc -l" 2>/dev/null); n=${n:-0}
    [ "$n" -ge 20 ] && break
    if [ "$n" = "$last" ]; then stall=$((stall+1)); else stall=0; last=$n; fi
    [ $stall -ge 8 ] && { python3 notify.py "[DeepFake] 재실행 $1 정체" "json $n/20"; stall=0; }
    sleep 240
  done
  mkdir -p /data2/deepfake/rerun/$1
  rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:"/tmp/rr/$1/*" /data2/deepfake/rerun/$1/ 2>/dev/null
  echo "$1 보호본 $(ls /data2/deepfake/rerun/$1/*.png 2>/dev/null|wc -l)"
}

swaps () { # $1=태그
  local C=$1 S=/tmp/rrsrc_$1
  rm -rf $S; mkdir -p $S
  while read i; do cp /data2/deepfake/rerun/$C/$i.png $S/ 2>/dev/null; done < /tmp/common17.txt
  python3 - "$S" "$C" <<'PY'
import csv,sys,os
s,c=sys.argv[1],sys.argv[2]
ids=[l.strip() for l in open('/tmp/common17.txt') if l.strip()]
with open(f'/tmp/rr_{c}.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['pair_id','source','target'])
    for i in ids:
        if os.path.exists(f'{s}/{i}.png'):
            w.writerow([i,f'{s}/{i}.png','/data2/deepfake/target_candidates/m1.5.png'])
PY
  export CUDA_VISIBLE_DEVICES=0
  PAIRS_CSV=/tmp/rr_$C.csv OUT=$O/simswap_$C   ~/miniforge3/envs/simswap/bin/python swap_simswap_pair.py     >>/tmp/rr.log 2>&1
  PAIRS_CSV=/tmp/rr_$C.csv OUT=$O/inswapper_$C ~/miniforge3/envs/instantid/bin/python swap_inswapper_pair.py  >>/tmp/rr.log 2>&1
  PAIRS_CSV=/tmp/rr_$C.csv OUT=$O/ipadapter_$C ~/miniforge3/envs/ip-adapter/bin/python swap_ipadapter_pair.py >>/tmp/rr.log 2>&1
  ( cd /data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap && \
    PYTHONNOUSERSITE=1 PAIRS_CSV=/tmp/rr_$C.csv OUT=$O/instantid_$C CUDA_VISIBLE_DEVICES=0 \
    /data2/cache/pipeline/envs/instantid_official/bin/python $R/swap_instantid_pair.py >>/tmp/rr.log 2>&1 )
  PAIRS_CSV=/tmp/rr_$C.csv STAGE=/tmp/rrbs_$C ~/miniforge3/envs/blendface/bin/python prep_blendswap_pairs.py  >>/tmp/rr.log 2>&1
  STAGE=/tmp/rrbs_$C OUT=$O/blendswap_$C ~/miniforge3/envs/blendface/bin/python swap_blendswap_pair.py        >>/tmp/rr.log 2>&1
  ( cd /data2/deepfake/DeepFake_Prevention/Prevention/Face-Adapter && rm -rf /tmp/fa_o_$C && \
    CUDA_VISIBLE_DEVICES=0 timeout 2400 ~/miniforge3/envs/ip-adapter/bin/python infer.py -s $S -t /tmp/fa_tgt -o /tmp/fa_o_$C >/tmp/fa_$C.log 2>&1
    D=$O/faceadapter_$C; rm -rf $D; mkdir -p $D; cp /tmp/fa_o_$C/swap/*.png $D/ 2>/dev/null )
  DF=/data2/deepfake/DeepFake_Prevention/Prevention/no_prompt_image_edit/DiffFace
  W=/tmp/rrdf_$C; rm -rf $W; mkdir -p $W/data/src $W/data/targ $W/output
  for f in main.py optimization models utils checkpoints; do ln -sfn $DF/$f $W/$f; done
  cp $S/*.png $W/data/src/ 2>/dev/null
  for f in $W/data/src/*.png; do cp $T $W/data/targ/$(basename $f); done
  ( cd $W && CUDA_VISIBLE_DEVICES=0 ~/miniforge3/envs/DiffFace/bin/python main.py --gpu_id 0 >>/tmp/rr.log 2>&1 )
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
    DIFFSWAP_MTCNN_FILL_PY=$HOME/miniforge3/envs/blendface/bin/python DIFFSWAP_GPU=0 python pipeline.py >>/tmp/rr.log 2>&1 )
  mkdir -p $O/diffswap_$C
  for dd in $D/data/portrait/swap_res_ori/diffswap_0.01/*/; do sid=$(basename $dd); cp "$dd/m1.5.png" $O/diffswap_$C/$sid.png 2>/dev/null; done
  cd $R
  # 예산 대조군 VAE 2종 (Blackwell) — GPU 가 빌 때까지 대기해 OOM 경합을 막는다
  while true; do
    used=$(timeout 60 ssh -o ConnectTimeout=15 -p 2222 deepfake@BLACKWELL_HOST 'nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits' 2>/dev/null)
    [ "${used:-99999}" -lt 5000 ] && break
    sleep 300
  done
  rsync -a -e "ssh -p 2222" $S/ deepfake@BLACKWELL_HOST:/tmp/rrsrc_$C/ 2>/dev/null
  timeout 2400 ssh -p 2222 deepfake@BLACKWELL_HOST "KLEIN_SIZE=4b SRC_DIR=/tmp/rrsrc_$C OUT=/tmp/rrvae/klein4b_$C BODY=/tmp/m15.png CUDA_VISIBLE_DEVICES=0 $PY /tmp/klein_swap.py" >>/tmp/rrvae.log 2>&1
  timeout 3600 ssh -p 2222 deepfake@BLACKWELL_HOST "QWEN_MODEL=Qwen/Qwen-Image-Edit-2511 BFS_LORA=bfs_head_v5_2511_original.safetensors BFS_PROMPT='$UP' SRC_DIR=/tmp/rrsrc_$C OUT=/tmp/rrvae/qwen2511_$C BODY=/tmp/m15.png CUDA_VISIBLE_DEVICES=0 $PY /tmp/qwen_batch_lora.py" >>/tmp/rrvae.log 2>&1
  for m in klein4b qwen2511; do
    mkdir -p $O/${m}_$C
    rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:"/tmp/rrvae/${m}_$C/*" $O/${m}_$C/ 2>/dev/null
  done
  echo "$C: ss=$(ls $O/simswap_$C/*.png 2>/dev/null|wc -l) df=$(ls $O/diffface_$C/*.png 2>/dev/null|wc -l) ds=$(ls $O/diffswap_$C/*.png 2>/dev/null|wc -l) fa=$(ls $O/faceadapter_$C/*.png 2>/dev/null|wc -l) ins=$(ls $O/inswapper_$C/*.png 2>/dev/null|wc -l) ipa=$(ls $O/ipadapter_$C/*.png 2>/dev/null|wc -l) bs=$(ls $O/blendswap_$C/*.png 2>/dev/null|wc -l) iid=$(ls $O/instantid_$C/*.png 2>/dev/null|wc -l) k4=$(ls $O/klein4b_$C/*.png 2>/dev/null|wc -l) q11=$(ls $O/qwen2511_$C/*.png 2>/dev/null|wc -l)"
}

python3 notify.py "[DeepFake] 절제 재실행 시작" "E_IRSE / E_G360 / E_R50 — 각 인코더 하나씩만.
채점은 glintr100 과 벤치마크 규약 IR-SE-50 두 가지로 병기합니다."
for P in "E_G360:g360" "E_R50:r50" "NOIRSE:g360_r50" "NOG360:irse_r50"; do
  attack ${P%%:*} ${P##*:} && swaps ${P%%:*}
done
python3 notify.py "[DeepFake] 절제 재실행 완료" "E_IRSE/E_G360/E_R50 공격+스왑 완료."
echo RERUN_DONE
