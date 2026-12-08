#!/bin/bash
# E4S RGI 모델 자동 재시도 (Google Drive 한도 해제 대기)
cd /data2/deepfake/DeepFake_Prevention/Prevention/e4s
PY=/data2/cache/pipeline/envs/instantid_faceswap/bin/python
for i in $(seq 1 48); do
  n=$(find pretrained_ckpts/e4s -type f -size +10M 2>/dev/null | wc -l)
  [ "$n" -ge 1 ] && { cd /data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
    python3 notify.py "[DeepFake] E4S 가중치 확보 성공" "재시도 $i회차에 RGI 모델 다운로드 완료.
$(find /data2/deepfake/DeepFake_Prevention/Prevention/e4s/pretrained_ckpts/e4s -type f -size +10M -exec ls -la {} \; | awk '{print $5, $9}')"; exit 0; }
  $PY -c "
import gdown
try: gdown.download_folder('https://drive.google.com/drive/folders/1tZUcXDBeOibC6jcMCtgRRz67pzrAHeHL', output='pretrained_ckpts/e4s', quiet=True, use_cookies=False)
except Exception as e: pass
" >/dev/null 2>&1
  sleep 1800
done
cd /data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
python3 notify.py "[DeepFake] E4S 가중치 24시간 재시도 실패" "Google Drive 한도가 24시간 내 해제되지 않았습니다.
수동 다운로드 필요:
  https://drive.google.com/open?id=1tZUcXDBeOibC6jcMCtgRRz67pzrAHeHL
  -> e4s/pretrained_ckpts/e4s/ 에 배치 (iteration_30000.pt)
우회법: 본인 Google Drive에 사본 생성 후 다운로드하면 한도 회피 가능"
