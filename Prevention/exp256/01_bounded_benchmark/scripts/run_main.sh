#!/bin/bash
# =============================================================================
# exp256 메인 실험 (2026-09-29 재구성)
#   해상도 : 소스·타깃 256 (PNG 전용, JPEG 재인코딩 없음)
#   모델   : DiT 4종 (Qwen 2509/2511, Klein 4B/9B) — Blackwell
#   조건   : clean + 방어 7종
#            Initiative, Anti-Forgery, DF-RAP, FaceShield eps8/eps12, Ours eps8/eps12
#   데이터 : CelebA-HQ 200쌍 먼저, VGGFace2-HQ 200쌍은 그 뒤
#
# 사용: bash /data2/deepfake/exp256/run_main.sh [celeba|vgg]
# 진행: bash /data2/deepfake/exp256/status.sh
# =============================================================================
set -u
DS=${1:-celeba}
E=/data2/deepfake/exp256
P=/data2/deepfake/DeepFake_Prevention/Prevention
BW="ssh -p 2222 deepfake@BLACKWELL_HOST"
PY_BW='~/Proactive_Defense/envs/protect_image/bin/python'
SIM=$HOME/miniforge3/envs/simswap/bin/python
FS=$HOME/miniforge3/envs/faceshield/bin
UP="head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving the hair, eye color, nose structure of Picture 2. copy the direction of the eye, head rotation, micro expressions from Picture 1, high quality, sharp details, 4k.  Describe the expression in Picture 1 and copy it to the new image."

SRC=$E/src256/$DS
IDS=$E/ids_$DS.txt
mkdir -p $E/prot/$DS $E/csv $E/results $E/logs

echo "=========== exp256 메인 실험 [$DS] 시작 $(date) ==========="
bash $P/swap_runners/check_pins.sh || { echo "[main] ABORT 지문 불일치"; exit 1; }
n_src=$(ls $SRC/*.png 2>/dev/null | wc -l)
[ "$n_src" -ge 200 ] || { echo "[main] ABORT 소스 $n_src장"; exit 1; }
echo "[main] 소스 $n_src장 (PNG)"

free_local () { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $1; }
wait_gpu () { while [ "$(free_local $1)" -lt ${2:-20000} ]; do echo "  GPU$1 대기 $(free_local $1)MiB $(date +%H:%M)"; sleep 300; done; }

# ---------------------------------------------------------------- 1) 보호본
echo "--- 1단계: 보호본 생성 ---"

# Ours eps 8 / 12  (Blackwell, PNG 입력)
$BW "mkdir -p /tmp/exp256"
rsync -a -e "ssh -p 2222" $SRC/ deepfake@BLACKWELL_HOST:/tmp/exp256/png_$DS/
rsync -a -e "ssh -p 2222" $IDS deepfake@BLACKWELL_HOST:/tmp/exp256/ids_$DS.txt
rsync -a -e "ssh -p 2222" $P/attack_eot_pilot.py deepfake@BLACKWELL_HOST:~/Proactive_Defense/InstantID-faceswap/attack_eot_pilot_v2.py
for eps in 8 12; do
  out=$E/prot/$DS/ours$eps
  [ "$(ls $out/*.png 2>/dev/null | wc -l)" -ge 200 ] && { echo "[prot] ours$eps 완료됨"; continue; }
  # 원격 잔여물 재사용 방지: 이전 실행분이 남아 있으면 그대로 회수되어 버린다
  $BW "rm -rf /tmp/exp256/ours${eps}_$DS"
  t0=$(date +%s)
  $BW "cd ~/Proactive_Defense/InstantID-faceswap && PYTHONNOUSERSITE=1 /home/deepfake/miniforge3/envs/instantid/bin/python attack_eot_pilot_v2.py \
       --eps $eps.0 --eot_k 4 --eot_min 0.25 --steps 200 --r50_only \
       --sids_file /tmp/exp256/ids_$DS.txt --src_img_dir /tmp/exp256/png_$DS \
       --mapping_path /tmp/exp256/ids_$DS.txt --out_dir /tmp/exp256/ours${eps}_$DS --gpu 0" \
       >> $E/logs/attack_${DS}_$eps.log 2>&1
  mkdir -p $out
  rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:/tmp/exp256/ours${eps}_$DS/ $out/
  echo "[prot] ours$eps = $(ls $out/*.png 2>/dev/null|wc -l)/200 ($(( $(date +%s)-t0 ))s)"
done

# FaceShield eps 8 / 12  (로컬 GPU1)
for eps in 8 12; do
  out=$E/prot/$DS/fs$eps
  [ "$(ls $out/*.png 2>/dev/null | wc -l)" -ge 200 ] && { echo "[prot] fs$eps 완료됨"; continue; }
  wait_gpu 1 18000
  case $eps in 8) PORT=29608;; 12) PORT=29612;; esac
  RAW=$E/fs_raw/${DS}_$eps; t0=$(date +%s)
  ( cd $P/iccv25_faceshield && CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 $FS/torchrun \
      --nproc_per_node=1 --nnodes=1 --master_addr=127.0.0.1 --master_port=$PORT --node_rank=0 \
      ddpwrapper.py --module 'attack' --seed 7730 \
      --model_path runwayml/stable-diffusion-v1-5 --vae_model_path stabilityai/sd-vae-ft-mse \
      --unet_config utils/unet/unet_config15.json \
      --pretrained_ip_adapter_path utils/unet/ip_adapter/ip-adapter_sd15.bin \
      --image_encoder_path h94/IP-Adapter \
      --pretrained_arcface50_path models/arcface50_checkpoint.tar \
      --pretrained_arcface100_path models/arcface100_checkpoint.tar \
      --save_path $RAW --resize_shape 256 --proj_func l1 --attn_func l2 --attn_threshold 0.2 \
      --arc_func cosine --total_iter 30 --noise_clamp $eps --step_size 1 \
      --image_path $SRC ) >> $E/logs/fs_${DS}_$eps.log 2>&1
  mkdir -p $out
  for d in $RAW/total_iter30/step_size1.0/noise_clamp$eps/\[*\]; do
    sid=$(basename "$d" | tr -d "[]"); [ -f "$d/protected.png" ] && cp "$d/protected.png" "$out/$sid.png"
  done
  echo "[prot] fs$eps = $(ls $out/*.png 2>/dev/null|wc -l)/200 ($(( $(date +%s)-t0 ))s)"
done

# Initiative / Anti-Forgery  (로컬 GPU1, 256 네이티브)
for m in init anti; do
  out=$E/prot/$DS/$m
  [ "$(ls $out/*.png 2>/dev/null | wc -l)" -ge 200 ] && { echo "[prot] $m 완료됨"; continue; }
  wait_gpu 1 12000
  t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=1 METHOD=$m SRC_DIR=$SRC OUT_DIR=$out EPS=0.05 \
    $SIM $E/prot_baselines.py >> $E/logs/${m}_$DS.log 2>&1
  echo "[prot] $m = $(ls $out/*.png 2>/dev/null|wc -l)/200 ($(( $(date +%s)-t0 ))s)"
done

# DF-RAP  (로컬 GPU1, 원 코드의 자체 기본 타깃 사용)
out=$E/prot/$DS/dfrap
if [ "$(ls $out/*.png 2>/dev/null | wc -l)" -lt 200 ]; then
  wait_gpu 1 12000
  python3 - "$E" "$DS" <<'PY'
import csv, os, sys
E, ds = sys.argv[1:3]
ids=[l.strip() for l in open(f"{E}/ids_{ds}.txt") if l.strip()]
with open(f"{E}/csv/local_{ds}.csv","w",newline="") as f:
    w=csv.writer(f); w.writerow(["pair_id","source","target"])
    for i in ids: w.writerow([i, f"{E}/src256/{ds}/{i}.png", f"{E}/tgt256/{ds}/{i}.png"])
print("local CSV", len(ids))
PY
  t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=1 PAIRS_CSV=$E/csv/local_$DS.csv OUT=$out \
    $SIM $P/swap_runners/dfrap_batch.py >> $E/logs/dfrap_$DS.log 2>&1
  echo "[prot] dfrap = $(ls $out/*.png 2>/dev/null|wc -l)/200 ($(( $(date +%s)-t0 ))s)"
fi

# 예산 검증
echo "--- 보호본 예산 확인 ---"
/data2/cache/pipeline/envs/frscore/bin/python $E/check_budget.py $DS

# ---------------------------------------------------------------- 2) 스왑
echo "--- 2단계: DiT 스왑 (Blackwell) ---"
rsync -a -e "ssh -p 2222" $E/tgt256/$DS/ deepfake@BLACKWELL_HOST:/tmp/exp256/tgt_$DS/
for cond in clean ours8 fs8 init anti dfrap ours12 fs12; do
  SD=$E/src256/$DS; [ "$cond" != clean ] && SD=$E/prot/$DS/$cond
  n=$(ls $SD/*.png 2>/dev/null | wc -l)
  [ "$n" -ge 200 ] || { echo "[swap] $cond 소스 $n장 — 건너뜀"; continue; }
  rsync -a -e "ssh -p 2222" $SD/ deepfake@BLACKWELL_HOST:/tmp/exp256/s_${cond}_$DS/
  $BW "python3 - <<'PY'
import csv, os
ids=sorted(f[:-4] for f in os.listdir('/tmp/exp256/s_${cond}_$DS') if f.endswith('.png'))
tg=sorted(f for f in os.listdir('/tmp/exp256/tgt_$DS') if f.endswith('.png'))
with open('/tmp/exp256/bw_${cond}_$DS.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['pair_id','source','target'])
    for i,t in zip(ids,tg): w.writerow([i, f'/tmp/exp256/s_${cond}_$DS/{i}.png', f'/tmp/exp256/tgt_$DS/{t}'])
print('CSV', len(ids))
PY"
  for m in klein4b klein9b qwen2511 qwen2509; do
    O=$E/swaps/$DS/$cond/$m
    [ "$(ls $O/*.png 2>/dev/null | wc -l)" -ge 200 ] && continue
    t0=$(date +%s)
    case $m in
      klein4b)  CMD="KLEIN_SIZE=4b";;
      klein9b)  CMD="KLEIN_SIZE=9b";;
      qwen2511) CMD="QWEN_MODEL=Qwen/Qwen-Image-Edit-2511 BFS_LORA=bfs_head_v5_2511_original.safetensors BFS_PROMPT='$UP'";;
      qwen2509) CMD="QWEN_MODEL=Qwen/Qwen-Image-Edit-2509 BFS_LORA=bfs_head_v4_qwen_image_edit_2509.safetensors BFS_PROMPT='$UP'";;
    esac
    case $m in klein*) SCRIPT=/tmp/klein_swap_pair.py;; qwen*) SCRIPT=/tmp/qwen_batch_lora_pair.py;; esac
    $BW "CUDA_VISIBLE_DEVICES=0 $CMD PAIRS_CSV=/tmp/exp256/bw_${cond}_$DS.csv OUT=/tmp/exp256/swaps/$DS/$cond/$m $PY_BW $SCRIPT" \
        >> $E/logs/swap_${DS}.log 2>&1
    mkdir -p $O
    rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:/tmp/exp256/swaps/$DS/$cond/$m/ $O/ 2>/dev/null
    echo "[swap] $DS/$cond/$m = $(ls $O/*.png 2>/dev/null|wc -l)/200 ($(( $(date +%s)-t0 ))s) $(date +%m-%d\ %H:%M)"
  done
done

echo "MAIN_${DS}_DONE $(date)"
