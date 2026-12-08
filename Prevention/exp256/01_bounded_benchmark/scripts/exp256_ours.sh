#!/bin/bash
set -u
P=/data2/deepfake/DeepFake_Prevention/Prevention; cd $P
E=/data2/deepfake/exp256
BW="ssh -p 2222 deepfake@BLACKWELL_HOST"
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
echo "PROT_OURS_DONE $(date)"
