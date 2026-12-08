#!/bin/bash
cd /data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
BW="timeout 60 ssh -o ConnectTimeout=15 -p 2222 deepfake@BLACKWELL_HOST"
until [ "$($BW 'ls /tmp/tauswap/qwen2511_G4/*.png 2>/dev/null|wc -l' 2>/dev/null)" -ge 17 ]; do sleep 120; done
for m in klein4b qwen2511; do
  mkdir -p /data2/deepfake/tauswap/${m}_G4
  rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:"/tmp/tauswap/${m}_G4/*" /data2/deepfake/tauswap/${m}_G4/ 2>/dev/null
done
python3 notify.py "[DeepFake] G4 VAE 스왑 완료" "klein4b=$(ls /data2/deepfake/tauswap/klein4b_G4/*.png 2>/dev/null|wc -l) qwen2511=$(ls /data2/deepfake/tauswap/qwen2511_G4/*.png 2>/dev/null|wc -l) / 17"
echo QWEN_G4_DONE
