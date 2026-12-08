#!/bin/bash
# Blackwell 격자 작업자. 목록 뒤쪽 칸부터 가져가 로컬 run_cells 와 겹침을 줄인다.
# 공격 스크립트가 이미지 단위로 png+json 존재 시 건너뛰므로 중복은 안전하다.
set -u
R=/data2/deepfake/exp256/runs/tau_grid_1024
RB=/home/deepfake/exp256_assist/tau_grid_1024
PYB=/home/deepfake/miniforge3/envs/instantid/bin/python
BW="deepfake@BLACKWELL_HOST"
SSH="ssh -n -p 2222 -o ConnectTimeout=20"

echo "[bw] fill1024 스왑 종료 대기 $(date)"
while $SSH $BW 'pgrep -f "qwen_batch[_]lora_pair|klein[_]swap_pair" >/dev/null'; do sleep 60; done
echo "[bw] 스왑 종료 $(date)"

# 자산 준비
$SSH $BW "mkdir -p $RB/src $RB/out"
rsync -a -e "ssh -p 2222" /data2/deepfake/DeepFake_Prevention/Prevention/attack_cw_unbounded.py \
      /data2/deepfake/DeepFake_Prevention/Prevention/differentiable_arcface.py $BW:$RB/
scp -P 2222 -q $R/ids_main.txt $BW:$RB/
for i in $(cat $R/ids_main.txt); do
  rsync -a -e "ssh -p 2222" /data2/deepfake/face_swap_dataset/source_celeba/$i.png $BW:$RB/src/
done

run_cell () {   # $1=tag  $2=tau_vae  $3=tau_id
  echo "[bw] $1 (tau_vae=$2 tau_id=$3) 시작 $(date +%H:%M)"
  timeout 25 ssh -n -p 2222 $BW "cd $RB && PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 setsid nohup $PYB $RB/attack_cw_unbounded.py \
    --eps 8.0 --eot_k 4 --eot_min 0.25 --steps 800 --bsearch 10 --c_init 1000 --lr 0.003 \
    --seed 7730 --es_patience 8 --es_tol 0.005 --log_steps 0 --r50_only \
    --w_vae 1.0 --w_id 1.0 --tau_vae $2 --tau_id $3 \
    --irse_ckpt $RB/../weights/irse101.tar --r50_onnx $RB/../weights/arcface_w600k_r50.onnx \
    --antelope_root /home/deepfake/Proactive_Defense/InstantID-faceswap \
    --sids_file $RB/ids_main.txt --mapping_path $RB/ids_main.txt \
    --src_img_dir $RB/src --out_dir $RB/out/$1 --gpu 0 \
    </dev/null > $RB/$1.log 2>&1 & exit 0"
  mkdir -p $R/out/main/$1
  for k in $(seq 1 240); do
    rsync -a -e "ssh -p 2222" $BW:$RB/out/$1/ $R/out/main/$1/ 2>/dev/null
    n=$(ls $R/out/main/$1/*.png 2>/dev/null | wc -l)
    alive=$($SSH $BW 'pgrep -cf "attack_cw[_]unbounded"' 2>/dev/null | head -1); [ -z "$alive" ] && alive=0
    echo "[bw] $(date +%H:%M) $1 $n/4  원격=$alive"
    [ "$n" -ge 4 ] && { echo "[bw] $1 완료 $(date +%H:%M)"; return 0; }
    [ "$alive" = "0" ] && [ "$k" -gt 2 ] && { echo "[bw] $1 원격 종료 (회수 $n/4) — $RB/$1.log 확인"; return 1; }
    sleep 180
  done
}

run_cell G_V50I40 0.50 0.40
run_cell G_V35I40 0.35 0.40
run_cell G_V50I15 0.50 0.15
echo "[bw] 작업자 종료 $(date)"
