#!/bin/bash
# vmid256_p1 — GAN·Diff 스왑 (1장 파일럿, 8칸). irs256_p1/swap_irs.sh 복사본: 런 경로·조건(QMR…FNI 8칸)·작업폴더 접두어(vm_)·로그 이름(swap_vm_)만 바꿈.
# img00000025 1장 × VAE(Qwen/FLUX) × 마스크 × 신원(r50/IRSE-101) 8칸. clean 은 T5·t5fill 사본(provenance_copies.tsv). DiT 4모델은 run_cidr_cells.py 가 따로 한다.
#
# 사용: swap_t5.sh <GPU번호>   simswap·blendswap·instantid·diffswap·diffface
#       swap_t5.sh cpu          uniface (facefusion ORT 는 libcudnn.so.9 부재로 CPU — A2·tau_lo256 과 같다)
#
# 실행 단위 = (모델, 조건, 장) 1쌍 실행 — tau_lo256 과 같은 방식이라 clean 과 두 칸이 같은 조건으로 비교된다
#   (DiffSwap 은 1쌍 구성이라 z_src = 자기 타깃, InstantID 는 IID_SEED=0 으로 장마다 같은 시드).
# 러너 원본은 수정하지 않는다. 바뀌는 것은 PAIRS_CSV(그 장 1행) · SRC_OVERRIDE_DIR(칸 폴더) · 출력 폴더뿐이다.
#   DiffSwap 블록은 A2 드라이버처럼 PYTHONNOUSERSITE 를 걸지 않는다(내부 MTCNN 보정이 blendface env 를 하위 프로세스로 부른다).
# GPU 게이트 완화본(swap_od_ng.sh→swap_irs.sh, 11-17 사용자 지시 "로컬은 겹치더라도 같이 돌려"): 빈 GPU 대기 없이,
#   빈 메모리 MINFREE(기본 12000) MiB 이상이면 작업 하나를 시작한다. 그 외는 swap_od.sh 와 같다.
# 여러 작업자 동시 실행 가능: (모델, 조건, 장)마다 mkdir 잠금. 실패하면 2회까지 다시 시도한다.
# 보호본이 아직 없는 장은 5분 뒤 다시 본다. 공격 감시자가 끝났는데(DONE 또는 프로세스 종료) 장이 비면 남은 것만 하고 종료.
# 출력이 있으면 건너뛴다(덮어쓰지 않음).
set -u
E=/data2/deepfake/exp256; R=$E/runs/vmid256_p1
RUN=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
IID=/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap
IIDPY=/data2/cache/pipeline/envs/instantid_official/bin/python
DFS=/data2/deepfake/DeepFake_Prevention/Prevention/no_prompt_image_edit/DiffSwap
A1=$E/runs/a1_256gan; A2=$E/runs/a2_256diff
IDS=$(cat $R/ids_main.txt)
G=$1
MINFREE=${MINFREE:-12000}
if [ "$G" = cpu ]; then MODELS="uniface"; else MODELS="simswap blendswap instantid diffswap diffface"; fi
CONDS="QMR QMI QNR QNI FMR FMI FNR FNI"
mkdir -p $R/logs/diffswap $R/swaps $R/locks
LOG=$R/logs/swap_vm_$G.log
py () { echo /home/deepfake/miniforge3/envs/$1/bin/python; }
log () { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $LOG; }
srcdir () { case $1 in clean|clean_r2) echo "";; *) echo "$R/out/main/$1";; esac; }
have () { [ -s "$R/swaps/$1/$2/$3.png" ]; }                     # 모델 조건 장
ready () { case $1 in clean|clean_r2) return 0;; *) [ -f "$R/out/main/$1/$2.png" ] && [ -f "$R/out/main/$1/$2.json" ];; esac; }
wanted () { [ "$2" != clean_r2 ] || [ "$1" = diffface ]; }      # clean_r2 는 DiffFace 만(잡음 바닥)
attack_over () {                                                # 공격 러너 bw_pilot.py (out/main/launcher.pid) 기준
  [ -f $R/out/main/DONE ] && return 0
  local p; p=$(cat $R/out/main/launcher.pid 2>/dev/null)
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
wait_gpu () {                                                    # 11-17 사용자 지시: 남의 작업과 겹쳐도 실행.
  [ "$G" = cpu ] && return 0                                     # 남은 안전장치 = 빈 메모리 MINFREE MiB 이상일 때만 새 작업 시작
  local fr
  while :; do
    fr=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$G" 2>/dev/null)
    [[ "$fr" =~ ^[0-9]+$ ]] && [ "$fr" -ge $MINFREE ] && return 0
    log "GPU$G 빈 메모리 ${fr}MiB < ${MINFREE} — 1분 뒤 다시"; sleep 60
  done
}

# ── 모델별 1쌍 실행 (출력: $R/swaps/<모델>/<조건>/<장>.png) ─────────────────
run_simswap () { local c=$1 s=$2 O=$R/swaps/simswap/$1 SD; SD=$(srcdir $c); mkdir -p $O
  ( cd $RUN && env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=$G PAIRS_CSV=$R/pairs/$s.csv OUT=$O ${SD:+SRC_OVERRIDE_DIR=$SD} \
      $(py simswap) swap_simswap_pair.py ) >> $R/logs/simswap.log 2>&1; }

run_blendswap () { local c=$1 s=$2 O=$R/swaps/blendswap/$1 ST=$R/stage/blendswap/${1}__$2 SD; SD=$(srcdir $c)
  rm -rf $ST; mkdir -p $O $ST
  ( cd $RUN && env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=$G PAIRS_CSV=$R/pairs/$s.csv STAGE=$ST ${SD:+SRC_OVERRIDE_DIR=$SD} \
      $(py instantid) $A1/prep_blendswap_pairs_det.py && \
    env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=$G STAGE=$ST OUT=$O $(py blendface) swap_blendswap_pair.py ) \
    >> $R/logs/blendswap.log 2>&1; }

run_instantid () { local c=$1 s=$2 O=$R/swaps/instantid/$1 SD; SD=$(srcdir $c); mkdir -p $O
  ( cd $IID && env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=$G IID_SEED=0 PAIRS_CSV=$R/pairs/$s.csv OUT=$O ${SD:+SRC_OVERRIDE_DIR=$SD} \
      $IIDPY $A1/swap_instantid_pair_seed_fast.py ) >> $R/logs/instantid.log 2>&1; }

run_uniface () { local c=$1 s=$2 O=$R/swaps/uniface/$1 SD; SD=$(srcdir $c); mkdir -p $O
  ( cd $RUN && env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES= PAIRS_CSV=$R/pairs/$s.csv OUT=$O ${SD:+SRC_OVERRIDE_DIR=$SD} \
      $(py facefusion) swap_uniface_pair.py ) >> $R/logs/uniface.log 2>&1; }

run_diffswap () { local c=$1 s=$2 O=$R/swaps/diffswap/$1 W=$R/work_dfs/${1}__$2 SD TGT f; SD=$(srcdir $c); SD=${SD:-$E/src256/celeba}
  TGT=$(tail -n +2 $R/pairs/$s.csv | head -1 | cut -d, -f3)
  mkdir -p $O; rm -rf $W; mkdir -p $W/tests $W/data/portrait_jpg/source $W/data/portrait_jpg/target
  for f in checkpoints configs data_preprocessing fill_mtcnn_scrfd.py ldm pipeline.py src utils; do ln -s $DFS/$f $W/$f; done
  ln -s $DFS/tests/face_swap.sh $W/tests/face_swap.sh; cp $A2/dfs_seed/faceswap_portrait.py $W/tests/faceswap_portrait.py
  cp "$SD/$s.png" $W/data/portrait_jpg/source/$s.png; cp "$TGT" $W/data/portrait_jpg/target/$s.png
  ( cd $W && export PATH=$HOME/miniforge3/envs/diffswap_env/bin:$PATH && \
    DIFFSWAP_PAIRED=1 DIFFSWAP_GPU=$G DIFFSWAP_SEED=0 DIFFSWAP_MTCNN_FILL_PY=$(py blendface) python pipeline.py ) \
    > $R/logs/diffswap/${c}__$s.log 2>&1
  f=$W/data/portrait/swap_res_ori/diffswap_0.01/$s/$s.png; [ -f $f ] && cp $f $O/$s.png
  rm -rf $W/data/portrait; }                                   # 중간 산출물은 지운다(장마다 수백 MB)

run_diffface () { local c=$1 s=$2 O=$R/swaps/diffface/$1 OC=$R/work_dff/vm_${1}__$2 SD; SD=$(srcdir $c); SD=${SD:-$E/src256/celeba}
  mkdir -p $O $R/work_dff; rm -rf $OC
  bash $RUN/swap_dfface_pair.sh $R/pairs/$s.csv $SD $OC $G >> $R/logs/diffface.log 2>&1   # 작업 폴더 /tmp/dfio_pair_vm_<조건>__<장>
  [ -f $OC/$s.png ] && cp $OC/$s.png $O/$s.png
  rm -rf /tmp/dfio_pair_vm_${c}__$s; }

# ── 본 루프 ────────────────────────────────────────────────────────────────
log "=== swap_vm 시작 (PID $$, GPU $G, 모델 $MODELS, 게이트 완화 MINFREE=$MINFREE) ==="
while :; do
  did=0; pend=0
  for c in $CONDS; do
    for s in $IDS; do
      for m in $MODELS; do
        wanted $m $c || continue
        have $m $c $s && continue
        ready $c $s || { pend=1; continue; }
        L=$R/locks/${m}__${c}__$s
        [ -d $L ] && continue                                # 다른 작업자가 잡았거나 포기한 작업
        wait_gpu                                             # GPU 를 기다리는 동안에는 잠금을 쥐지 않는다
        mkdir $L 2>/dev/null || continue
        ts=$(date +%s); run_$m $c $s; sec=$(( $(date +%s)-ts ))
        if have $m $c $s; then
          log "$m/$c/$s 완료 ${sec}초"
        else
          nf=$(( $(cat $R/locks/fails_${m}__${c}__$s 2>/dev/null || echo 0) + 1 )); echo $nf > $R/locks/fails_${m}__${c}__$s
          if [ $nf -lt 3 ]; then rmdir $L; log "$m/$c/$s 실패 #$nf ${sec}초 — 잠금 해제(재시도)"
          else log "$m/$c/$s 실패 #$nf ${sec}초 — 포기"; fi
        fi
        did=1
      done
    done
  done
  [ $did -eq 1 ] && continue
  [ $pend -eq 0 ] && break
  if attack_over; then log "공격 감시자 종료 — 보호본 없는 장이 남은 채 종료"; break; fi
  sleep 300
done
for m in $MODELS; do
  for c in $CONDS; do wanted $m $c || continue; n=0; for s in $IDS; do have $m $c $s && n=$((n+1)); done; log "[$m] $c 출력 $n/$(echo $IDS | wc -w)"; done
done
log "=== swap_vm 종료 ==="
