#!/bin/bash
# τ_arc 스윕 (앙상블 조건): R11(−0.50) 기준, T70(−0.70)·T90(−0.90) 추가
# λ 1:1, τ_vae 0.10, ID 3인코더 max, 소스 20장, 단일 타겟 m1.5 (R11과 동일 프로토콜)
cd /data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
BW="timeout 120 ssh -o ConnectTimeout=20 -p 2222 deepfake@BLACKWELL_HOST"
CS='~/Proactive_Defense/qwen_edit_attack/celeba_study'
PY='~/Proactive_Defense/envs/protect_image/bin/python'
UP="head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving the hair, eye color, nose structure of Picture 2. copy the direction of the eye, head rotation, micro expressions from Picture 1, high quality, sharp details, 4k.  Describe the expression in Picture 1 and copy it to the new image."

# 1) 인코더 검정 공격 종료 대기 (Blackwell 해제)
while true; do
  b3=$($BW 'ls /tmp/enc/B3/*.json 2>/dev/null|wc -l' 2>/dev/null)
  b2=$($BW 'ls /tmp/enc/B2/*.json 2>/dev/null|wc -l' 2>/dev/null)
  [ "${b3:-0}" -ge 100 ] && [ "${b2:-0}" -ge 100 ] && break
  sleep 300
done
python3 notify.py "[DeepFake] τ_arc 스윕 시작" "인코더 검정 공격 종료로 Blackwell 해제. T70(−0.70)·T90(−0.90) 공격을 시작합니다."

# 2) 공격 2조건 동시
for CFG in "T70:-0.70" "T90:-0.90"; do
  N=${CFG%%:*}; T=${CFG##*:}
  $BW "cd $CS && setsid nohup env CUDA_VISIBLE_DEVICES=0 STEPS=200 BSEARCH=3 \
      LAM_VAE=1.0 LAM_ARC=1.0 LAM_NET=0 ID_MODE=max3 MERGE=max IRSE_CKPT=/tmp/irse101.tar \
      TAU_VAE=0.10 TAU_ARC=$T EOT_K=4 EOT_MIN=0.25 \
      SRC_DIR=/tmp/idonly20/src MASK_DIR=$CS/masks_celebahq OUT_DIR=/tmp/tau/$N \
      $PY attack_ensemble.py > /tmp/tau/$N.log 2>&1 < /dev/null & echo ok" >/dev/null 2>&1
done
# 완료 대기
while true; do
  a=$($BW 'ls /tmp/tau/T70/*.json 2>/dev/null|wc -l' 2>/dev/null)
  b=$($BW 'ls /tmp/tau/T90/*.json 2>/dev/null|wc -l' 2>/dev/null)
  [ "${a:-0}" -ge 20 ] && [ "${b:-0}" -ge 20 ] && break
  sleep 300
done
python3 notify.py "[DeepFake] τ_arc 공격 완료" "T70=$($BW 'ls /tmp/tau/T70/*.json|wc -l' 2>/dev/null)  T90=$($BW 'ls /tmp/tau/T90/*.json|wc -l' 2>/dev/null) — 스왑 시작"

# 3) R11 공통 17장으로 소스 구성
$BW "for N in T70 T90; do rm -rf /tmp/tausrc/\$N; mkdir -p /tmp/tausrc/\$N; while read i; do cp /tmp/tau/\$N/\$i.png /tmp/tausrc/\$N/ 2>/dev/null; done < /tmp/common17.txt; done" >/dev/null 2>&1

# 4) VAE 스왑 (Blackwell)
for N in T70 T90; do
  for M in "klein4b:KLEIN_SIZE=4b:/tmp/klein_swap.py" "qwen2511:QWEN_MODEL=Qwen/Qwen-Image-Edit-2511:/tmp/qwen_batch_lora.py"; do
    MM=${M%%:*}; EV=$(echo $M | cut -d: -f2); SC=${M##*:}
    EXTRA=""; [ "$MM" = "qwen2511" ] && EXTRA="BFS_LORA=bfs_head_v5_2511_original.safetensors BFS_PROMPT='$UP'"
    $BW "$EV $EXTRA SRC_DIR=/tmp/tausrc/$N OUT=/tmp/tauswap/${MM}_$N BODY=/tmp/m15.png CUDA_VISIBLE_DEVICES=0 setsid nohup $PY $SC > /tmp/tauvae.log 2>&1 < /dev/null & echo ok" >/dev/null 2>&1
    i=0; while [ $i -lt 90 ]; do
      c=$($BW "ls /tmp/tauswap/${MM}_$N/*.png 2>/dev/null|wc -l" 2>/dev/null)
      [ "${c:-0}" -ge 17 ] && break; sleep 60; i=$((i+1))
    done
    echo "$MM/$N = $c"
  done
done
for N in T70 T90; do for M in klein4b qwen2511; do
  mkdir -p /data2/deepfake/tauswap/${M}_$N
  rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:"/tmp/tauswap/${M}_$N/*" /data2/deepfake/tauswap/${M}_$N/ 2>/dev/null
done; done

# 5) ID 3종 스왑 (로컬, R11과 동일 프로토콜 = 단일 타겟)
T=/data2/deepfake/target_candidates/m1.5.png
for N in T70 T90; do
  rm -rf /tmp/tauid_$N; mkdir -p /tmp/tauid_$N
  mkdir -p /data2/deepfake/tau/$N
  rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:"/tmp/tausrc/$N/*" /data2/deepfake/tau/$N/ 2>/dev/null
  cp /data2/deepfake/tau/$N/*.png /tmp/tauid_$N/ 2>/dev/null
  O=/data2/deepfake/tauswap
  SRC_DIR=/tmp/tauid_$N OUT=$O/uniface_$N TARGET=$T ~/miniforge3/envs/facefusion/bin/python swap_uniface.py >>/tmp/tauid.log 2>&1
  B=/tmp/taubs_$N; rm -rf $B; mkdir -p $B
  /data2/cache/pipeline/envs/instantid_faceswap/bin/python - "/tmp/tauid_$N" "$B" <<'PY' >>/tmp/tauid.log 2>&1
import sys, cv2, glob, os
from insightface.app import FaceAnalysis
from insightface.utils import face_align
src,out=sys.argv[1],sys.argv[2]
app=FaceAnalysis(name='antelopev2', root='/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap', providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640,640)); app.det_model.det_thresh=0.05
for p in sorted(glob.glob(src+'/*.png')):
    im=cv2.imread(p); f=app.get(im)
    if not f: continue
    f=sorted(f,key=lambda x:(x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]
    cv2.imwrite(f"{out}/{os.path.basename(p)}", face_align.norm_crop(im, landmark=f['kps'], image_size=112))
PY
  SRC_DIR=$B OUT=$O/blendswap_$N TARGET=/tmp/m15_t256.png CUDA_VISIBLE_DEVICES=1 ~/miniforge3/envs/simswap/bin/python swap_blendswap.py >>/tmp/tauid.log 2>&1
  D=/data2/deepfake/DeepFake_Prevention/Prevention/no_prompt_image_edit/DiffSwap
  cd $D && rm -rf data/portrait_jpg data/portrait && mkdir -p data/portrait_jpg/source data/portrait_jpg/target
  cp /tmp/tauid_$N/*.png data/portrait_jpg/source/ 2>/dev/null; cp $T data/portrait_jpg/target/
  export PATH=$HOME/miniforge3/envs/diffswap_env/bin:$PATH
  DIFFSWAP_GPU=1 python pipeline.py >>/tmp/tauid.log 2>&1
  mkdir -p $O/diffswap_$N
  for dd in $D/data/portrait/swap_res_ori/diffswap_0.01/*/; do sid=$(basename $dd); cp "$dd/m1.5.png" $O/diffswap_$N/$sid.png 2>/dev/null; done
  cd /data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
done
python3 notify.py "[DeepFake] τ_arc 스윕 스왑 완료" "$(for N in T70 T90; do echo -n "$N: "; for m in klein4b qwen2511 uniface blendswap diffswap; do echo -n "$m=$(ls /data2/deepfake/tauswap/${m}_$N/*.png 2>/dev/null|wc -l) "; done; echo; done)

집계 준비 완료."
echo TAU_ARC_DONE
