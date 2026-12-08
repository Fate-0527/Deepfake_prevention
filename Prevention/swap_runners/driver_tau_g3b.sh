#!/bin/bash
set -u
# τ_arc 재검증 — 확정 손실항(G3b, 3항 max)에서의 포화점 탐색.
# 기존 -0.50 은 인코더 1개 구성에서 정한 값이라 3항 max 에서 재검증이 필요하다.
# -0.50 조건은 절제실험 G3b 를 그대로 재사용한다(동일 소스/마스크/EOT/STEPS).
R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners; cd $R
BW="timeout 120 ssh -o ConnectTimeout=20 -p 2222 deepfake@BLACKWELL_HOST"
CS='~/Proactive_Defense/qwen_edit_attack/celeba_study'
PY='~/Proactive_Defense/envs/protect_image/bin/python'
T=/data2/deepfake/target_candidates/m1.5.png
O=/data2/deepfake/tauswap
UP="head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving the hair, eye color, nose structure of Picture 2. copy the direction of the eye, head rotation, micro expressions from Picture 1, high quality, sharp details, 4k.  Describe the expression in Picture 1 and copy it to the new image."

attack () {  # $1=태그 $2=TAU_ARC
  $BW "cd $CS && rm -rf /tmp/tg/$1 && mkdir -p /tmp/tg/$1 && setsid nohup env CUDA_VISIBLE_DEVICES=0 \
    STEPS=200 BSEARCH=3 LAM_VAE=1.0 LAM_ARC=1.0 LAM_NET=0 ID_MODE=irse_g360_r50 MERGE=max \
    IRSE_CKPT=/tmp/irse101.tar R50_ONNX=/tmp/arcface_w600k_r50.onnx TAU_VAE=0.10 TAU_ARC=$2 \
    EOT_K=4 EOT_MIN=0.25 SRC_DIR=/tmp/idonly20/src MASK_DIR=\$PWD/masks_celebahq OUT_DIR=/tmp/tg/$1 \
    $PY attack_ensemble.py > /tmp/tg/$1.log 2>&1 < /dev/null & echo ok" >/dev/null 2>&1
  local last=-1 stall=0
  while true; do
    local n=$($BW "ls /tmp/tg/$1/*.json 2>/dev/null|wc -l" 2>/dev/null); n=${n:-0}
    [ "$n" -ge 20 ] && break
    if [ "$n" = "$last" ]; then stall=$((stall+1)); else stall=0; last=$n; fi
    [ $stall -ge 8 ] && { python3 notify.py "[DeepFake] τ스윕 $1 정체" "json $n/20"; stall=0; }
    sleep 240
  done
  mkdir -p /data2/deepfake/tau_g3b/$1
  rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:"/tmp/tg/$1/*" /data2/deepfake/tau_g3b/$1/ 2>/dev/null
  echo "$1 보호본 $(ls /data2/deepfake/tau_g3b/$1/*.png 2>/dev/null|wc -l)"
}

swaps () {  # $1=태그
  local C=$1 S=/tmp/tgsrc_$1
  rm -rf $S; mkdir -p $S
  while read i; do cp /data2/deepfake/tau_g3b/$C/$i.png $S/ 2>/dev/null; done < /tmp/common17.txt
  python3 - "$S" "$C" <<'PY'
import csv,sys,os
s,c=sys.argv[1],sys.argv[2]
ids=[l.strip() for l in open('/tmp/common17.txt') if l.strip()]
with open(f'/tmp/tg_{c}.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['pair_id','source','target'])
    for i in ids:
        if os.path.exists(f'{s}/{i}.png'):
            w.writerow([i,f'{s}/{i}.png','/data2/deepfake/target_candidates/m1.5.png'])
PY
  export CUDA_VISIBLE_DEVICES=0
  PAIRS_CSV=/tmp/tg_$C.csv OUT=$O/simswap_$C   ~/miniforge3/envs/simswap/bin/python swap_simswap_pair.py     >>/tmp/tg.log 2>&1
  PAIRS_CSV=/tmp/tg_$C.csv OUT=$O/inswapper_$C ~/miniforge3/envs/instantid/bin/python swap_inswapper_pair.py  >>/tmp/tg.log 2>&1
  PAIRS_CSV=/tmp/tg_$C.csv OUT=$O/ipadapter_$C ~/miniforge3/envs/ip-adapter/bin/python swap_ipadapter_pair.py >>/tmp/tg.log 2>&1
  ( cd /data2/deepfake/DeepFake_Prevention/Prevention/Face-Adapter && rm -rf /tmp/fa_o_$C && \
    CUDA_VISIBLE_DEVICES=0 timeout 2400 ~/miniforge3/envs/ip-adapter/bin/python infer.py -s $S -t /tmp/fa_tgt -o /tmp/fa_o_$C >/tmp/fa_$C.log 2>&1
    D=$O/faceadapter_$C; rm -rf $D; mkdir -p $D; cp /tmp/fa_o_$C/swap/*.png $D/ 2>/dev/null )
  # DiffFace
  DF=/data2/deepfake/DeepFake_Prevention/Prevention/no_prompt_image_edit/DiffFace
  W=/tmp/tgdf_$C; rm -rf $W; mkdir -p $W/data/src $W/data/targ $W/output
  for f in main.py optimization models utils checkpoints; do ln -sfn $DF/$f $W/$f; done
  cp $S/*.png $W/data/src/ 2>/dev/null
  for f in $W/data/src/*.png; do cp $T $W/data/targ/$(basename $f); done
  ( cd $W && CUDA_VISIBLE_DEVICES=0 ~/miniforge3/envs/DiffFace/bin/python main.py --gpu_id 0 >>/tmp/tg.log 2>&1 )
  mkdir -p $O/diffface_$C
  python3 - "$W" "$O/diffface_$C" <<'PY'
import sys, glob, os, shutil
w,out=sys.argv[1],sys.argv[2]
ids=[os.path.basename(p)[:-4] for p in sorted(glob.glob(f'{w}/data/src/*.png'))]
for step,pid in enumerate(ids):
    p=f'{w}/output/{step}_3.png'
    if os.path.exists(p): shutil.copy(p, f'{out}/{pid}.png')
PY
  # DiffSwap
  D=/data2/deepfake/DeepFake_Prevention/Prevention/no_prompt_image_edit/DiffSwap
  ( cd $D && rm -rf data/portrait_jpg data/portrait && mkdir -p data/portrait_jpg/source data/portrait_jpg/target
    cp $S/*.png data/portrait_jpg/source/ 2>/dev/null; cp $T data/portrait_jpg/target/
    export PATH=$HOME/miniforge3/envs/diffswap_env/bin:$PATH
    DIFFSWAP_GPU=0 python pipeline.py >>/tmp/tg.log 2>&1 )
  mkdir -p $O/diffswap_$C
  for dd in $D/data/portrait/swap_res_ori/diffswap_0.01/*/; do sid=$(basename $dd); cp "$dd/m1.5.png" $O/diffswap_$C/$sid.png 2>/dev/null; done
  cd $R
  # VAE 감시용 2종 (Blackwell)
  $BW "for m in klein4b qwen2511; do rm -rf /tmp/tgvae/\${m}_$C; done" >/dev/null 2>&1
  rsync -a -e "ssh -p 2222" $S/ deepfake@BLACKWELL_HOST:/tmp/tgsrc_$C/ 2>/dev/null
  timeout 2400 ssh -p 2222 deepfake@BLACKWELL_HOST "KLEIN_SIZE=4b SRC_DIR=/tmp/tgsrc_$C OUT=/tmp/tgvae/klein4b_$C BODY=/tmp/m15.png CUDA_VISIBLE_DEVICES=0 $PY /tmp/klein_swap.py" >>/tmp/tgvae.log 2>&1
  timeout 3600 ssh -p 2222 deepfake@BLACKWELL_HOST "QWEN_MODEL=Qwen/Qwen-Image-Edit-2511 BFS_LORA=bfs_head_v5_2511_original.safetensors BFS_PROMPT='$UP' SRC_DIR=/tmp/tgsrc_$C OUT=/tmp/tgvae/qwen2511_$C BODY=/tmp/m15.png CUDA_VISIBLE_DEVICES=0 $PY /tmp/qwen_batch_lora.py" >>/tmp/tgvae.log 2>&1
  for m in klein4b qwen2511; do
    mkdir -p $O/${m}_$C
    rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:"/tmp/tgvae/${m}_$C/*" $O/${m}_$C/ 2>/dev/null
  done
  echo "$C: ss=$(ls $O/simswap_$C/*.png 2>/dev/null|wc -l) df=$(ls $O/diffface_$C/*.png 2>/dev/null|wc -l) ds=$(ls $O/diffswap_$C/*.png 2>/dev/null|wc -l) fa=$(ls $O/faceadapter_$C/*.png 2>/dev/null|wc -l) ins=$(ls $O/inswapper_$C/*.png 2>/dev/null|wc -l) ipa=$(ls $O/ipadapter_$C/*.png 2>/dev/null|wc -l) k4=$(ls $O/klein4b_$C/*.png 2>/dev/null|wc -l) q25=$(ls $O/qwen2511_$C/*.png 2>/dev/null|wc -l)"
}

python3 notify.py "[DeepFake] τ_arc 재검증 시작" "확정 손실항(3항 max)에서 τ_arc 포화점을 찾습니다.
-0.30 / -0.70 / -0.90 을 새로 돌리고 -0.50 은 절제실험 G3b 재사용.
본 실험 Stage3 은 일시 중단했습니다(CelebA-HQ 5장 생성분 보존)."
for P in "A30:-0.30" "A70:-0.70" "A90:-0.90"; do
  attack ${P%%:*} ${P##*:} && swaps ${P%%:*}
done
python3 notify.py "[DeepFake] τ_arc 재검증 완료" "A30/A70/A90 공격+스왑 완료. G3b(-0.50)와 비교 가능."
echo TAU_G3B_DONE
