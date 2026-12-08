#!/bin/bash
set -u
# 본실험 스왑: 보호본 112장 x 9종 생성모델
#   TAG=<태그> CW=<보호본디렉터리> O=<출력루트> bash driver_swap112.sh
# 파일럿(driver_cw8_pilot.sh)과 동일 로직이나 타임아웃을 장수에 비례해 잡는다.
# VAE 4종은 Blackwell 전용이고 약 69초/장이므로 112장이면 모델당 2.2시간.
#
# 목적 - 표 2/3의 "Ours"가 무예산 구형 G4로 채점되어 있어 논문 기술과 어긋난다.
#        112장 전면 재생성(13~17시간) 전에, 2,824장 CW-8 세트와 112장 평가셋이
#        겹치는 9장만으로 CIDR이 어느 대역인지 조기 확인한다.
# 주의 - n=9는 방향 판단용이다. 논문 수치가 아니다.
#
# 전제 - 2,824장 공격이 계속 돌고 있다. GPU를 뺏지 않도록 Blackwell은 여유
#        메모리를 확인한 뒤에만 사용하고, 로컬은 잔여 VRAM에 들어가는 모델만 쓴다.

R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners; cd $R
BW="timeout 120 ssh -o ConnectTimeout=20 -p 2222 deepfake@BLACKWELL_HOST"
PY='~/Proactive_Defense/envs/protect_image/bin/python'
# 보호본 소스와 출력 경로는 환경변수로 바꿀 수 있다 (예산 민감도 파일럿 재사용).
# 기본값은 eps=8/255 세트로, 인자 없이 실행하면 기존 동작과 동일하다.
TAG=${TAG:-cw8}
CW=${CW:-/data2/deepfake/fsbench/prot/celebahq_test2824_cw8}
T=/data2/deepfake/target_candidates/m1.5.png
S=/tmp/${TAG}pilot_src
O=${O:-/data2/deepfake/${TAG}pilot}
CSV=/tmp/${TAG}pilot_pairs.csv
LOG=/tmp/${TAG}pilot.log
UP="head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving the hair, eye color, nose structure of Picture 2. copy the direction of the eye, head rotation, micro expressions from Picture 1, high quality, sharp details, 4k.  Describe the expression in Picture 1 and copy it to the new image."

# --- 대상 9장: g4_full(112장 평가셋)과 CW-8 완료분의 교집합 ------------------
mkdir -p $S $O
rm -f $S/*.png
python3 - "$CW" "$S" "$CSV" "$T" <<'PY'
import os, sys, csv
cw, s, csvp, tgt = sys.argv[1:5]
g4 = {os.path.splitext(f)[0] for f in os.listdir('/data2/deepfake/g4_full')}
have = {os.path.splitext(f)[0] for f in os.listdir(cw) if f.endswith('.png')}
ids = sorted(g4 & have)
import shutil
for i in ids:
    shutil.copy(os.path.join(cw, i + '.png'), os.path.join(s, i + '.png'))
with open(csvp, 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['pair_id', 'source', 'target'])
    for i in ids:
        w.writerow([i, f'{s}/{i}.png', tgt])
print('pilot ids:', len(ids), ids)
PY
N=$(ls $S/*.png 2>/dev/null | wc -l)
echo "[swap112] 소스 $N장 준비 ($S)"
[ "$N" -lt 1 ] && { echo "소스 없음 - 중단"; exit 1; }

# --- 로컬 5종 (GAN 2 + 확산 3) ----------------------------------------------
# 공격이 GPU0/1을 각 21GB 쓰고 있다. 잔여 ~28GB에 들어가는 경량 모델만 여기서.
free_local () { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | sed -n "$(( $1 + 1 ))p"; }

run_local () {  # $1=모델명  $2...=커맨드
  local m=$1; shift
  local f=$(free_local 1)
  # 2026-09-11 06:06 자동 업데이트로 NVML 라이브러리(580.178)와 커널 모듈(580.173)이
  # 어긋나 nvidia-smi 가 숫자 대신 오류문을 낸다. CUDA 연산은 정상이므로(A6000 두 대
  # 행렬곱 검증) 이 경우 여유 검사를 생략하고 진행한다.
  if ! [[ "$f" =~ ^[0-9]+$ ]]; then
    echo "[swap112] $m GPU 여유 확인 불가(NVML 불일치) - 검사 생략"
  elif [ "$f" -lt 12000 ]; then
    echo "[swap112] $m 건너뜀 - GPU1 여유 ${f}MiB (12GB 미만)"; return
  fi
  echo "[swap112] $m 시작 (GPU1 여유 ${f}MiB)"
  timeout $(( N * 60 + 1800 )) "$@" >>$LOG 2>&1
  echo "[swap112] $m = $(ls $O/$m/*.png 2>/dev/null | wc -l)/$N"
}

export CUDA_VISIBLE_DEVICES=1

run_local simswap env PAIRS_CSV=$CSV OUT=$O/simswap \
  $HOME/miniforge3/envs/simswap/bin/python swap_simswap_pair.py

run_local uniface env PAIRS_CSV=$CSV OUT=$O/uniface \
  $HOME/miniforge3/envs/facefusion/bin/python swap_uniface_pair.py

PAIRS_CSV=$CSV STAGE=/tmp/${TAG}bs \
  /data2/cache/pipeline/envs/instantid_faceswap/bin/python prep_blendswap_pairs.py >>$LOG 2>&1
run_local blendswap env STAGE=/tmp/${TAG}bs OUT=$O/blendswap \
  $HOME/miniforge3/envs/simswap/bin/python swap_blendswap_pair.py

# instantid env 는 2026-08-26 diffusers 0.40.0 일괄 업그레이드로 파손됐다
# (prepare_control_image 가 crops_coords/resize_mode 를 필수로 요구).
# 파이프라인 파일이 0.25.1 기준이므로 전용 env 를 쓴다. driver_iid_fix.sh 와 동일.
( cd /data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap && \
  PYTHONNOUSERSITE=1 PAIRS_CSV=$CSV OUT=$O/instantid CUDA_VISIBLE_DEVICES=1 \
  /data2/cache/pipeline/envs/instantid_official/bin/python $R/swap_instantid_pair.py >>$LOG 2>&1 )
echo "[swap112] instantid = $(ls $O/instantid/*.png 2>/dev/null | wc -l)/$N"

D=/data2/deepfake/DeepFake_Prevention/Prevention/no_prompt_image_edit/DiffSwap
( cd $D && rm -rf data/portrait_jpg data/portrait && \
  mkdir -p data/portrait_jpg/source data/portrait_jpg/target && \
  cp $S/*.png data/portrait_jpg/source/ && cp $T data/portrait_jpg/target/ && \
  export PATH=$HOME/miniforge3/envs/diffswap_env/bin:$PATH && \
  DIFFSWAP_MTCNN_FILL_PY=$HOME/miniforge3/envs/blendface/bin/python DIFFSWAP_GPU=1 \
  python pipeline.py >>$LOG 2>&1 )
mkdir -p $O/diffswap
for dd in $D/data/portrait/swap_res_ori/diffswap_0.01/*/; do
  sid=$(basename $dd); cp "$dd/m1.5.png" $O/diffswap/$sid.png 2>/dev/null
done
echo "[swap112] diffswap = $(ls $O/diffswap/*.png 2>/dev/null | wc -l)/$N"
cd $R

# --- Blackwell 4종 (VAE-편집) -----------------------------------------------
# 20B급이라 40GB 이상 여유가 있을 때만. 한 번에 하나씩, 매번 재확인.
rsync -a -e "ssh -p 2222" $S/ deepfake@BLACKWELL_HOST:/tmp/${TAG}pilot_src/ 2>/dev/null

bw_free () { $BW 'nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits' 2>/dev/null; }

run_bw () {  # $1=모델명  $2=env문자열  $3=스크립트  $4=타임아웃초
  local m=$1 envs=$2 script=$3 to=$4
  local f=$(bw_free)
  if [ "${f:-0}" -lt 40000 ]; then
    echo "[swap112] $m 건너뜀 - Blackwell 여유 ${f}MiB (40GB 미만)"; return
  fi
  echo "[swap112] $m 시작 (Blackwell 여유 ${f}MiB)"
  timeout $to ssh -p 2222 deepfake@BLACKWELL_HOST \
    "$envs SRC_DIR=/tmp/${TAG}pilot_src OUT=/tmp/${TAG}pilot/$m BODY=/tmp/m15.png CUDA_VISIBLE_DEVICES=0 $PY $script" \
    >>$LOG 2>&1
  mkdir -p $O/$m
  rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:"/tmp/${TAG}pilot/$m/*" $O/$m/ 2>/dev/null
  echo "[swap112] $m = $(ls $O/$m/*.png 2>/dev/null | wc -l)/$N"
}

TO_VAE=$(( N * 120 + 1200 ))   # 장당 120초 여유 + 모델로딩
run_bw klein4b  "KLEIN_SIZE=4b" /tmp/klein_swap.py $TO_VAE
run_bw klein9b  "KLEIN_SIZE=9b" /tmp/klein_swap.py $TO_VAE
run_bw qwen2511 "QWEN_MODEL=Qwen/Qwen-Image-Edit-2511 BFS_LORA=bfs_head_v5_2511_original.safetensors BFS_PROMPT='$UP'" /tmp/qwen_batch_lora.py $TO_VAE
run_bw qwen2509 "QWEN_MODEL=Qwen/Qwen-Image-Edit-2509 BFS_LORA=bfs_head_v4_qwen_image_edit_2509.safetensors BFS_PROMPT='$UP'" /tmp/qwen_batch_lora.py $TO_VAE

echo "[swap112] 완료 요약:"
for m in simswap uniface instantid diffswap blendswap qwen2509 qwen2511 klein4b klein9b; do
  echo "  $m = $(ls $O/$m/*.png 2>/dev/null | wc -l)/$N"
done
echo SWAP112_DONE
