#!/bin/bash
set -u
# 무인 감독자: 재실행 4조건을 끝까지 책임진다.
#  - 공격 프로세스가 죽으면 자동 재시작 (알림만 하고 방치했던 사고 재발 방지)
#  - InstantID 가 0 이면 전용 env 로 보충
#  - 조건별/전체 완료 메일
#  - 마지막에 이중 채점 집계 실행
R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners; cd $R
SP=/tmp/claude-1001/-data2-deepfake-DeepFake-Prevention-Prevention/65496d0a-f7ea-4130-baa6-c1bde647ed0a/scratchpad
BWH="deepfake@BLACKWELL_HOST"
BW="timeout 90 ssh -o ConnectTimeout=20 -p 2222 $BWH"
CS='~/Proactive_Defense/qwen_edit_attack/celeba_study'
PY='~/Proactive_Defense/envs/protect_image/bin/python'
IID=/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap
IIDPY=/data2/cache/pipeline/envs/instantid_official/bin/python
O=/data2/deepfake/tauswap
MODELS="simswap diffface diffswap faceadapter inswapper ipadapter blendswap instantid klein4b qwen2511"
declare -A MODE=( [E_G360]=g360 [E_R50]=r50 [NOIRSE]=g360_r50 [NOG360]=irse_r50 )

note () { python3 notify.py "$1" "$2" >/dev/null 2>&1; echo "$(date +%m-%d\ %H:%M) $1"; }
swaps_done () { local c=$1 n=0; for m in $MODELS; do [ "$(ls $O/${m}_$c/*.png 2>/dev/null|wc -l)" -ge 17 ] && n=$((n+1)); done; echo $n; }
detail () { local c=$1 s=""; for m in $MODELS; do s="$s$m=$(ls $O/${m}_$c/*.png 2>/dev/null|wc -l) "; done; echo "$s"; }

restart_attack () {  # $1=조건
  local C=$1 M=${MODE[$C]}
  $BW "cd $CS && setsid nohup env CUDA_VISIBLE_DEVICES=0 \
    STEPS=200 BSEARCH=3 LAM_VAE=1.0 LAM_ARC=1.0 LAM_NET=0 ID_MODE=$M MERGE=max \
    IRSE_CKPT=/tmp/irse101.tar R50_ONNX=/tmp/arcface_w600k_r50.onnx TAU_VAE=0.10 TAU_ARC=-0.50 \
    EOT_K=4 EOT_MIN=0.25 SRC_DIR=/tmp/idonly20/src MASK_DIR=\$PWD/masks_celebahq OUT_DIR=/tmp/rr/$C \
    $PY attack_ensemble_enc.py >> /tmp/rr/$C.log 2>&1 < /dev/null & echo ok" >/dev/null 2>&1
  note "[DeepFake] $C 공격 자동 재시작" "공격 프로세스가 죽어 있어 재시작했습니다(기존 결과는 건너뜁니다)."
}

fill_instantid () {  # $1=조건
  local C=$1
  [ -f /tmp/rr_$C.csv ] || return 1
  [ "$(ls $O/instantid_$C/*.png 2>/dev/null|wc -l)" -ge 17 ] && return 0
  # 로컬 GPU 가 빌 때까지 대기
  local i=0
  while [ $i -lt 60 ]; do
    free=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | head -1)
    [ "${free:-99999}" -lt 3000 ] && break
    sleep 60; i=$((i+1))
  done
  mkdir -p $O/instantid_$C
  ( cd $IID && PYTHONNOUSERSITE=1 PAIRS_CSV=/tmp/rr_$C.csv OUT=$O/instantid_$C CUDA_VISIBLE_DEVICES=1 \
      $IIDPY $R/swap_instantid_pair.py >>/tmp/iid_sup.log 2>&1 )
  local n=$(ls $O/instantid_$C/*.png 2>/dev/null|wc -l)
  [ "$n" -ge 17 ] && note "[DeepFake] $C InstantID 보충 완료" "$n/17" \
                  || note "[DeepFake] ⚠ $C InstantID 보충 실패" "$n/17
$(tail -4 /tmp/iid_sup.log | cut -c1-300)"
}

./check_pins.sh >/dev/null 2>&1 || note "[DeepFake] ⚠ 지문 불일치" "실험 시작 전 핵심 파일 지문이 기준과 다릅니다. /tmp/pin_diff.txt 확인 필요."
note "[DeepFake] 무인 감독 시작" "재실행 4조건을 끝까지 관리합니다.
 - 공격 사망 시 자동 재시작
 - InstantID 0 이면 전용 env 로 보충
 - 조건별/전체 완료 알림
 - 마지막에 이중 채점 집계 후 결과 메일"

for C in E_G360 E_R50 NOIRSE NOG360; do
  last=-1; stall=0; i=0
  while [ $i -lt 900 ]; do          # 조건당 최대 15시간
    nj=$($BW "ls /tmp/rr/$C/*.json 2>/dev/null|wc -l" 2>/dev/null); nj=${nj:-0}
    ns=$(swaps_done $C)
    [ "$ns" -ge 10 ] && break
    # 공격이 미완인데 프로세스가 없으면 재시작
    if [ "$nj" -lt 20 ]; then
      alive=$($BW "pgrep -f attack_ensemble_enc | grep -v \$\$ | wc -l" 2>/dev/null)
      [ "${alive:-0}" -eq 0 ] && [ $stall -ge 5 ] && { restart_attack $C; stall=0; }
    fi
    # InstantID 만 남은 상태면 보충
    if [ "$ns" -eq 9 ] && [ "$(ls $O/instantid_$C/*.png 2>/dev/null|wc -l)" -lt 17 ]; then fill_instantid $C; fi
    cur="$nj-$ns"
    if [ "$cur" = "$last" ]; then stall=$((stall+1)); else stall=0; last=$cur; fi
    [ $stall -eq 40 ] && note "[DeepFake] ⚠ $C 40분 정체" "공격 json $nj/20, 스왑 $ns/10
$(detail $C)"
    sleep 60; i=$((i+1))
  done
  fill_instantid $C
  note "[DeepFake] $C 완료" "스왑 $(swaps_done $C)/10
$(detail $C)
보호본 $(ls /data2/deepfake/rerun/$C/*.png 2>/dev/null|wc -l)/20"
done

note "[DeepFake] 재실행 4조건 완료 — 집계 시작" "$(for C in E_G360 E_R50 NOIRSE NOG360; do echo "[$C] $(detail $C)"; done)"
cd $SP && /home/deepfake/miniforge3/envs/instantid/bin/python -u abl_all.py > $SP/abl_final.log 2>&1
cd $R && note "[DeepFake] 집계 완료" "$(grep -aE '담당 6종|전이 2종|예산대조' $SP/abl_final.log | head -8)

전체 표는 세션에서 확인하세요."
echo SUPERVISOR_DONE
