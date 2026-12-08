#!/bin/bash
# 1단계 보호본: Ours(eps 8, 12) = Blackwell, FaceShield(eps 8, 12) = 로컬 GPU1
#   256 해상도, r50 단독, 200스텝, CelebA 200 + VGG 200
set -u
P=/data2/deepfake/DeepFake_Prevention/Prevention; cd $P
E=/data2/deepfake/exp256
BW="ssh -p 2222 deepfake@BLACKWELL_HOST"

# ---------- Blackwell: Ours ----------
( for ds in celeba vgg; do
    rsync -a -e "ssh -p 2222" $E/srcjpg/$ds/ deepfake@BLACKWELL_HOST:/tmp/exp256/src_$ds/
    rsync -a -e "ssh -p 2222" $E/ids_$ds.txt deepfake@BLACKWELL_HOST:/tmp/exp256/ids_$ds.txt
  done
  for eps in 8 12; do
    for ds in celeba vgg; do
      out=$E/prot/$ds/ours$eps
      [ "$(ls $out/*.png 2>/dev/null | wc -l)" -ge 200 ] && { echo "[prot] ours$eps/$ds 이미 완료"; continue; }
      t0=$(date +%s)
      $BW "cd ~/Proactive_Defense/InstantID-faceswap && PYTHONNOUSERSITE=1 /home/deepfake/miniforge3/envs/instantid/bin/python attack_eot_pilot_v2.py --eps $eps.0 --eot_k 4 --eot_min 0.25 --steps 200 --r50_only --sids_file /tmp/exp256/ids_$ds.txt --src_img_dir /tmp/exp256/src_$ds --mapping_path /tmp/exp256/ids_$ds.txt --out_dir /tmp/exp256/ours${eps}_$ds --gpu 0" >> $P/exp256_attack.log 2>&1
      mkdir -p $out
      rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:/tmp/exp256/ours${eps}_$ds/ $out/
      echo "[prot] ours$eps/$ds = $(ls $out/*.png 2>/dev/null|wc -l)/200 ($(( $(date +%s)-t0 ))s)"
    done
  done
  echo "PROT_OURS_DONE $(date)" ) > $P/exp256_prot_ours.log 2>&1 &

# ---------- 로컬 GPU1: FaceShield ----------
( FS=/home/deepfake/miniforge3/envs/faceshield/bin
  for eps in 8 12; do
    for ds in celeba vgg; do
      out=$E/prot/$ds/fs$eps
      [ "$(ls $out/*.png 2>/dev/null | wc -l)" -ge 200 ] && { echo "[prot] fs$eps/$ds 이미 완료"; continue; }
      while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1)" -lt 18000 ]; do sleep 300; done
      RAW=$E/fs_raw/${ds}_$eps
      case $eps in 8) PORT=29608;; 12) PORT=29612;; esac
      t0=$(date +%s)
      ( cd $P/iccv25_faceshield && CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 $FS/torchrun \
        --nproc_per_node=1 --nnodes=1 --master_addr=127.0.0.1 --master_port=$PORT --node_rank=0 \
        ddpwrapper.py --module 'attack' --seed 7730 \
        --model_path runwayml/stable-diffusion-v1-5 --vae_model_path stabilityai/sd-vae-ft-mse \
        --unet_config utils/unet/unet_config15.json \
        --pretrained_ip_adapter_path utils/unet/ip_adapter/ip-adapter_sd15.bin \
        --image_encoder_path h94/IP-Adapter \
        --pretrained_arcface50_path models/arcface50_checkpoint.tar \
        --pretrained_arcface100_path models/arcface100_checkpoint.tar \
        --save_path $RAW \
        --resize_shape 256 --proj_func l1 --attn_func l2 --attn_threshold 0.2 --arc_func cosine \
        --total_iter 30 --noise_clamp $eps --step_size 1 \
        --image_path $E/src256/$ds ) >> $P/exp256_fs.log 2>&1
      mkdir -p $out; c=0
      for d in $RAW/total_iter30/step_size1.0/noise_clamp$eps/\[*\]; do
        sid=$(basename "$d" | tr -d "[]"); [ -f "$d/protected.png" ] && cp "$d/protected.png" "$out/$sid.png" && c=$((c+1))
      done
      echo "[prot] fs$eps/$ds = $c/200 ($(( $(date +%s)-t0 ))s)"
    done
  done
  echo "PROT_FS_DONE $(date)" ) > $P/exp256_prot_fs.log 2>&1 &
wait
echo "EXP256_PROT_ALL_DONE $(date)"
# 예산 확인
/data2/cache/pipeline/envs/frscore/bin/python - <<'PY'
import os, numpy as np
from PIL import Image
E="/data2/deepfake/exp256"
for ds in ("celeba","vgg"):
    for tag in ("ours8","ours12","fs8","fs12"):
        d=f"{E}/prot/{ds}/{tag}"
        if not os.path.isdir(d): print(f"{ds}/{tag}: 없음"); continue
        L=[];P=[]
        for f in sorted(os.listdir(d)):
            if not f.endswith(".png"): continue
            a=np.asarray(Image.open(f"{E}/src256/{ds}/{f}").convert("RGB"),np.float64)
            b=np.asarray(Image.open(f"{d}/{f}").convert("RGB"),np.float64)
            e=a-b; L.append(np.abs(e).max()); P.append(10*np.log10(255**2/max((e**2).mean(),1e-9)))
        print(f"{ds}/{tag}: n={len(L)} Linf 중앙 {np.median(L):.0f} 최대 {max(L):.0f} PSNR {np.mean(P):.2f}")
PY
