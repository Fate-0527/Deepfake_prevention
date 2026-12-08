#!/bin/bash
# A3b(2인코더) 스왑: DiffFace를 두 GPU에 절반씩 분할
set -u
R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
O=/data2/deepfake/idonly20_swaps
cd $R
# 회수
mkdir -p /data2/deepfake/idonly20/A3b
rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:"/tmp/idonly20/A3b/*" /data2/deepfake/idonly20/A3b/
# 소스 준비 (img00000117 제외, 다른 조건과 동일 집합)
rm -rf /tmp/s20_A3b /tmp/s20_A3b_h0 /tmp/s20_A3b_h1
mkdir -p /tmp/s20_A3b /tmp/s20_A3b_h0 /tmp/s20_A3b_h1
for f in /data2/deepfake/idonly20/A3b/*.png; do
  b=$(basename $f); [ "$b" = "img00000117.png" ] && continue; cp $f /tmp/s20_A3b/
done
i=0; for f in /tmp/s20_A3b/*.png; do
  if [ $((i % 2)) -eq 0 ]; then cp $f /tmp/s20_A3b_h0/; else cp $f /tmp/s20_A3b_h1/; fi; i=$((i+1))
done
echo "소스 $(ls /tmp/s20_A3b/*.png|wc -l)장 (h0=$(ls /tmp/s20_A3b_h0/*.png|wc -l), h1=$(ls /tmp/s20_A3b_h1/*.png|wc -l))"
# DiffFace 병렬 (GPU0/GPU1)
bash swap_dfface.sh /tmp/s20_A3b_h0 A3bh0 0 &
P0=$!
bash swap_dfface.sh /tmp/s20_A3b_h1 A3bh1 1 &
P1=$!
wait $P0 $P1
mkdir -p $O/A3b_diffface
cp $O/A3bh0_diffface/*.png $O/A3b_diffface/ 2>/dev/null
cp $O/A3bh1_diffface/*.png $O/A3b_diffface/ 2>/dev/null
echo "diffface=$(ls $O/A3b_diffface/*.png 2>/dev/null|wc -l)"
# 나머지: 빠른모델(GPU0) + DiffSwap(GPU1) 병렬
bash swap_fast.sh /tmp/s20_A3b A3b 0 &
P2=$!
bash swap_dfswap.sh /tmp/s20_A3b A3b 1 &
P3=$!
wait $P2 $P3
for m in simswap uniface blendswap diffswap diffface instantid; do
  echo -n "A3b_$m=$(ls $O/A3b_$m/*.png 2>/dev/null|wc -l) "
done; echo
echo A3B_SWAPS_DONE
