#!/bin/bash
# tau_lo256 T3 — GAN·Diff 스왑 (계획 results/PLAN_tau256_gan_diff.md v3 Task T3)
# img00000025 1쌍 × (clean + 35칸). DiT(klein9b·qwen2511)는 run_cidr_cells.py 가 따로 한다.
#
# 사용: swap_lo.sh <GPU번호>   simswap·blendswap·instantid·diffswap·diffface
#       swap_lo.sh cpu          uniface (facefusion ORT 는 libcudnn.so.9 부재로 CPU — A2 와 같다. 여기선 GPU 를 아예 가린다)
#
# 러너 원본은 수정하지 않고 A1(driver_v2·driver_v3_iid)·A2(driver_uniface·driver_diffswap_cond·dff_worker) 와
# 같은 호출을 쓴다. 바뀌는 것은 PAIRS_CSV(1행) · SRC_OVERRIDE_DIR(칸 폴더) · 출력 폴더뿐이다.
#   DiffSwap 블록은 A2 드라이버처럼 PYTHONNOUSERSITE 를 걸지 않는다(내부 MTCNN 보정이 blendface env 를 하위 프로세스로
#   부르는데, A2 가 그 조건에서 돌았다 — 같은 호출을 유지한다).
# DiffSwap·DiffFace 는 조건마다 1쌍 실행(계획 Review Focus 1·2). 결정성 확인용으로 clean 을 한 번 더(clean_r2) 돈다.
#
# GPU 게이트: 처음 잡을 때와 남의 프로세스를 본 뒤에는 10분 연속으로 (그 GPU 에 연산 프로세스 0개, 사용 < 1000 MiB,
#   A2 DiffFace 작업자 dff_worker*.sh <GPU> 없음) 이어야 시작한다 — A2 조각 사이 몇 초의 빈틈에 끼어들지 않기 위해서다.
# 여러 작업자 동시 실행 가능: (모델, 조건)마다 mkdir 잠금. 실패하면 잠금을 풀어 2회까지 다시 시도한다.
# 보호본이 아직 없는 칸은 5분 뒤 다시 본다. 공격 감시자가 끝났는데(DONE 또는 프로세스 종료) 칸이 비면 남은 것만 하고 종료.
# 출력이 있으면 건너뛴다(덮어쓰지 않음).
set -u
E=/data2/deepfake/exp256; R=$E/runs/tau_lo256
RUN=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
IID=/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap
IIDPY=/data2/cache/pipeline/envs/instantid_official/bin/python
DFS=/data2/deepfake/DeepFake_Prevention/Prevention/no_prompt_image_edit/DiffSwap
A1=$E/runs/a1_256gan; A2=$E/runs/a2_256diff
PAIR=$R/pair1.csv; SID=img00000025
TGT=$(tail -n +2 $PAIR | head -1 | cut -d, -f3)
G=$1
if [ "$G" = cpu ]; then MODELS="uniface"; else MODELS="simswap blendswap instantid diffswap diffface"; fi
CELLS=$(python3 -c "import json;print(' '.join(c['tag'] for c in json.load(open('$R/config.json'))['cells']))")
mkdir -p $R/logs $R/swaps $R/locks
LOG=$R/logs/swap_lo_$G.log
py () { echo /home/deepfake/miniforge3/envs/$1/bin/python; }
log () { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $LOG; }
srcdir () { case $1 in clean|clean_r2) echo "";; *) echo "$R/out/main/$1";; esac; }
have () { [ -s "$R/swaps/$1/$2/$SID.png" ]; }
ready () { case $1 in clean|clean_r2) return 0;; *) [ -f "$R/out/main/$1/$SID.png" ] && [ -f "$R/out/main/$1/$SID.json" ];; esac; }
attack_over () {
  [ -f $R/out/main/DONE ] && return 0
  local p; p=$(grep -o "감시자 시작 (PID [0-9]*" $R/out/main/supervisor.log 2>/dev/null | tail -1 | grep -o "[0-9]*$")
  [ -n "$p" ] && kill -0 "$p" 2>/dev/null && return 1
  return 0
}

# ── GPU 게이트 ─────────────────────────────────────────────────────────────
gpu_free () {
  local uuid used n
  uuid=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader 2>/dev/null | awk -F', ' -v g="$G" '$1==g{print $2}')
  [[ "$uuid" =~ ^GPU- ]] || return 1
  n=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | grep -c "$uuid")
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$G" 2>/dev/null)
  [[ "$used" =~ ^[0-9]+$ ]] && [[ "$n" =~ ^[0-9]+$ ]] || return 1
  [ "$n" -eq 0 ] && [ "$used" -lt 1000 ]
}
OWNED=0
wait_gpu () {
  [ "$G" = cpu ] && return 0
  if [ $OWNED -eq 1 ] && gpu_free; then return 0; fi
  OWNED=0; local ok=0
  log "GPU$G 확인 — 10분 연속 비어 있고 A2 작업자가 없어야 시작"
  while [ $ok -lt 10 ]; do
    if gpu_free && ! pgrep -f "dff_worker2?[.]sh $G\$" >/dev/null; then ok=$((ok+1)); else ok=0; fi
    sleep 60
  done
  OWNED=1; log "GPU$G 확보"
}

# ── 모델별 1회 실행 (출력: $R/swaps/<모델>/<조건>/$SID.png) ──────────────────
run_simswap () { local c=$1 O=$R/swaps/simswap/$1 SD; SD=$(srcdir $1); mkdir -p $O
  ( cd $RUN && env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=$G PAIRS_CSV=$PAIR OUT=$O ${SD:+SRC_OVERRIDE_DIR=$SD} \
      $(py simswap) swap_simswap_pair.py ) >> $R/logs/simswap.log 2>&1; }

run_blendswap () { local c=$1 O=$R/swaps/blendswap/$1 ST=$R/stage/blendswap/$1 SD; SD=$(srcdir $1)
  rm -rf $ST; mkdir -p $O $ST
  ( cd $RUN && env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=$G PAIRS_CSV=$PAIR STAGE=$ST ${SD:+SRC_OVERRIDE_DIR=$SD} \
      $(py instantid) $A1/prep_blendswap_pairs_det.py && \
    env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=$G STAGE=$ST OUT=$O $(py blendface) swap_blendswap_pair.py ) \
    >> $R/logs/blendswap.log 2>&1; }

run_instantid () { local c=$1 O=$R/swaps/instantid/$1 SD; SD=$(srcdir $1); mkdir -p $O
  ( cd $IID && env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=$G IID_SEED=0 PAIRS_CSV=$PAIR OUT=$O ${SD:+SRC_OVERRIDE_DIR=$SD} \
      $IIDPY $A1/swap_instantid_pair_seed_fast.py ) >> $R/logs/instantid.log 2>&1; }

run_uniface () { local c=$1 O=$R/swaps/uniface/$1 SD; SD=$(srcdir $1); mkdir -p $O
  ( cd $RUN && env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES= PAIRS_CSV=$PAIR OUT=$O ${SD:+SRC_OVERRIDE_DIR=$SD} \
      $(py facefusion) swap_uniface_pair.py ) >> $R/logs/uniface.log 2>&1; }

run_diffswap () { local c=$1 O=$R/swaps/diffswap/$1 W=$R/work_dfs/$1 SD f; SD=$(srcdir $1); SD=${SD:-$E/src256/celeba}
  mkdir -p $O; rm -rf $W; mkdir -p $W/tests $W/data/portrait_jpg/source $W/data/portrait_jpg/target
  for f in checkpoints configs data_preprocessing fill_mtcnn_scrfd.py ldm pipeline.py src utils; do ln -s $DFS/$f $W/$f; done
  ln -s $DFS/tests/face_swap.sh $W/tests/face_swap.sh; cp $A2/dfs_seed/faceswap_portrait.py $W/tests/faceswap_portrait.py
  cp "$SD/$SID.png" $W/data/portrait_jpg/source/$SID.png; cp "$TGT" $W/data/portrait_jpg/target/$SID.png
  ( cd $W && export PATH=$HOME/miniforge3/envs/diffswap_env/bin:$PATH && \
    DIFFSWAP_PAIRED=1 DIFFSWAP_GPU=$G DIFFSWAP_SEED=0 DIFFSWAP_MTCNN_FILL_PY=$(py blendface) python pipeline.py ) \
    > $R/logs/diffswap_$c.log 2>&1
  f=$W/data/portrait/swap_res_ori/diffswap_0.01/$SID/$SID.png; [ -f $f ] && cp $f $O/$SID.png
  log "  diffswap/$c $(grep -o '\[paired\] 1:1 페어 [0-9]*쌍' $R/logs/diffswap_$c.log | tail -1)"; }

run_diffface () { local c=$1 O=$R/swaps/diffface/$1 OC=$R/work_dff/lo_$1 SD; SD=$(srcdir $1); SD=${SD:-$E/src256/celeba}
  mkdir -p $O $R/work_dff; rm -rf $OC
  bash $RUN/swap_dfface_pair.sh $PAIR $SD $OC $G >> $R/logs/diffface.log 2>&1      # 작업 폴더 /tmp/dfio_pair_lo_<조건>
  [ -f $OC/$SID.png ] && cp $OC/$SID.png $O/$SID.png; }

# ── 본 루프 ────────────────────────────────────────────────────────────────
log "=== swap_lo 시작 (PID $$, GPU $G, 모델 $MODELS) ==="
while :; do
  did=0; pend=0
  for c in clean clean_r2 $CELLS; do
    for m in $MODELS; do
      if [ "$c" = clean_r2 ] && [ "$m" != diffswap ] && [ "$m" != diffface ]; then continue; fi
      have $m $c && continue
      ready $c || { pend=1; continue; }
      L=$R/locks/${m}__$c
      [ -d $L ] && continue                                  # 다른 작업자가 잡았거나 포기한 작업
      wait_gpu                                               # GPU 를 기다리는 동안에는 잠금을 쥐지 않는다
      mkdir $L 2>/dev/null || continue
      ts=$(date +%s); run_$m $c; sec=$(( $(date +%s)-ts ))
      if have $m $c; then
        log "$m/$c 완료 ${sec}초"
      else
        nf=$(( $(cat $R/locks/fails_${m}__$c 2>/dev/null || echo 0) + 1 )); echo $nf > $R/locks/fails_${m}__$c
        if [ $nf -lt 3 ]; then rmdir $L; log "$m/$c 실패 #$nf ${sec}초 — 잠금 해제(재시도)"
        else log "$m/$c 실패 #$nf ${sec}초 — 포기"; fi
      fi
      did=1
    done
  done
  [ $did -eq 1 ] && continue
  [ $pend -eq 0 ] && break
  if attack_over; then log "공격 감시자 종료 — 보호본 없는 칸이 남은 채 종료"; break; fi
  sleep 300
done
for m in $MODELS; do
  n=0; for c in clean clean_r2 $CELLS; do have $m $c && n=$((n+1)); done
  log "[$m] 출력 $n개"
done
log "=== swap_lo 종료 ==="
