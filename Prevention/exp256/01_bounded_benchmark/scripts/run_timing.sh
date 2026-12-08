#!/bin/bash
# 방어 7종 보호본 생성 시간 통합 측정.
#   공정성 조건: 같은 GPU(로컬 A6000 GPU1), 같은 소스 50장, 순차 실행(동시 실행 금지),
#   매번 출력 디렉터리를 비워 캐시 재사용이 없게 한다.
#   측정값은 모델 로딩을 포함한 벽시계 시간이다. N=50 이라 로딩은 충분히 분산된다.
set -u
E=/data2/deepfake/exp256
P=/data2/deepfake/DeepFake_Prevention/Prevention
SIM=$HOME/miniforge3/envs/simswap/bin/python
FS=$HOME/miniforge3/envs/faceshield/bin
N=50
GPU=1
W=$E/timing
SRC=$W/src
mkdir -p $W $SRC $E/logs
# 본실험 CelebA 소스에서 앞 N장
head -$N $E/ids_celeba.txt > $W/ids.txt
while read s; do cp -f $E/src256/celeba/$s.png $SRC/; done < $W/ids.txt
echo "=========== 보호본 생성 시간 측정 (N=$N, 로컬 GPU$GPU) $(date) ==========="
nvidia-smi --query-gpu=index,name,memory.free --format=csv,noheader -i $GPU
: > $W/result.csv
echo "method,n,total_sec,sec_per_image,device" >> $W/result.csv

rec () { echo "[time] $1 = $2장 / $3초 (장당 $(echo "scale=2;$3/$2"|bc)초)"; \
         echo "$1,$2,$3,$(echo "scale=3;$3/$2"|bc),A6000_GPU$GPU" >> $W/result.csv; }

# --- Initiative / Anti-Forgery
for m in init anti; do
  o=$W/out_$m; rm -rf $o; mkdir -p $o; t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=$GPU METHOD=$m SRC_DIR=$SRC OUT_DIR=$o EPS=0.05 \
    $SIM $E/prot_baselines.py >> $E/logs/timing_$m.log 2>&1
  rec $m $(ls $o/*.png 2>/dev/null|wc -l) $(( $(date +%s)-t0 ))
done

# --- DF-RAP
o=$W/out_dfrap; rm -rf $o; mkdir -p $o
python3 - "$E" "$W" <<'PY'
import csv, sys, os
E,W=sys.argv[1:3]
ids=[l.strip() for l in open(f"{W}/ids.txt") if l.strip()]
tg=sorted(f for f in os.listdir(f"{E}/tgt256/celeba") if f.endswith(".png"))
with open(f"{W}/pairs.csv","w",newline="") as f:
    w=csv.writer(f); w.writerow(["pair_id","source","target"])
    for i,t in zip(ids,tg): w.writerow([i, f"{W}/src/{i}.png", f"{E}/tgt256/celeba/{t}"])
PY
t0=$(date +%s)
CUDA_VISIBLE_DEVICES=$GPU PAIRS_CSV=$W/pairs.csv OUT=$o $SIM $P/swap_runners/dfrap_batch.py \
  >> $E/logs/timing_dfrap.log 2>&1
rec dfrap $(ls $o/*.png 2>/dev/null|wc -l) $(( $(date +%s)-t0 ))

# --- FaceShield eps 8 / 12 (원 설정 30 iter)
for eps in 8 12; do
  RAW=$W/fs_raw_$eps; o=$W/out_fs$eps; rm -rf $RAW $o; mkdir -p $o
  case $eps in 8) PORT=29808;; 12) PORT=29812;; esac
  t0=$(date +%s)
  ( cd $P/iccv25_faceshield && CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=1 $FS/torchrun \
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
      --image_path $SRC ) >> $E/logs/timing_fs$eps.log 2>&1
  sec=$(( $(date +%s)-t0 ))
  for d in $RAW/total_iter30/step_size1.0/noise_clamp$eps/\[*\]; do
    sid=$(basename "$d"|tr -d "[]"); [ -f "$d/protected.png" ] && cp "$d/protected.png" "$o/$sid.png"
  done
  rec fs$eps $(ls $o/*.png 2>/dev/null|wc -l) $sec
done

# --- Ours: 스텝(200/800) x eps(8/12) 네 조합.
#     200 vs 800 의 생성시간 차이를 같은 조건에서 직접 재기 위해 둘 다 넣는다.
for st in 200 800; do
for eps in 8 12; do
  o=$W/out_ours${st}e$eps; rm -rf $o; mkdir -p $o; t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=$GPU PYTHONNOUSERSITE=1 $HOME/miniforge3/envs/instantid/bin/python \
    $P/attack_eot_pilot.py --eps $eps.0 --eot_k 4 --eot_min 0.25 --steps $st --r50_only \
    --tau_vae 0.71 --tau_id -0.12 \
    --sids_file $W/ids.txt --src_img_dir $SRC --mapping_path $W/ids.txt \
    --out_dir $o --gpu 0 >> $E/logs/timing_ours${st}e$eps.log 2>&1
  rec ours${st}step_e$eps $(ls $o/*.png 2>/dev/null|wc -l) $(( $(date +%s)-t0 ))
done
done

echo "--- 결과 ---"; column -t -s, $W/result.csv
echo "TIMING_DONE $(date)"
