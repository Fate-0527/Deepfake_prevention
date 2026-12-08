#!/bin/bash
# 256 행렬 지표 0~3줄 채점 — CPU 24코어를 10칸으로(DiT 4칸 × 3코어, GAN·Diff 6칸 × 2코어), 끝나면 report + 메일.
# ORT 스레드는 score_matrix256.py 가 세션 생성을 감싸 SCORE_THREADS 로 묶는다(insightface 가 sess_options 를 버리는 문제).
set -u
E=/data2/deepfake/exp256; D=$E/results/matrix256
PY=/data2/cache/pipeline/envs/frscore/bin/python
job () {   # $1=코어범위 $2=스레드 $3=swap|prot $4=모델
  local name=${4:-prot} out=$D/${4:-prot}.csv ts=$(date +%s)
  [ -f $out ] && { echo "[$name] 있음 — 건너뜀"; return; }
  env CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 TF_CPP_MIN_LOG_LEVEL=2 SCORE_THREADS=$2 \
      OMP_NUM_THREADS=$2 MKL_NUM_THREADS=$2 OPENBLAS_NUM_THREADS=$2 OMP_WAIT_POLICY=PASSIVE \
      taskset -c $1 $PY -I $E/score_matrix256.py $3 $out ${4:-} > $D/log_$name.txt 2>&1
  echo "[$(date +%H:%M)] $name 종료 rc=$? $(( ($(date +%s)-ts)/60 ))분"
}
t0=$(date +%s); echo "=== 시작 $(date)"
( job 0-2   3 swap qwen2509 ) &
( job 3-5   3 swap qwen2511 ) &
( job 6-8   3 swap klein4b ) &
( job 9-11  3 swap klein9b ) &
( job 12-13 2 swap simswap; job 12-13 2 prot ) &
( job 14-15 2 swap blendswap ) &
( job 16-17 2 swap uniface ) &
( job 18-19 2 swap instantid ) &
( job 20-21 2 swap diffswap ) &
( job 22-23 2 swap diffface ) &
wait
echo "[$(date +%H:%M)] 장별 채점 종료 $(( ($(date +%s)-t0)/60 ))분 — csv $(ls $D/*.csv | wc -l)/11"
env CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 $PY -I $E/score_matrix256.py report $E/results/matrix256_metrics $D/*.csv > $D/log_report.txt 2>&1
echo "report rc=$?"
{ echo "256 행렬 지표 0~3줄 채점 완료 ($(( ($(date +%s)-t0)/60 ))분)"; echo; cat $E/results/matrix256_metrics.md; } \
  | PYTHONNOUSERSITE=1 /home/deepfake/miniforge3/envs/instantid/bin/python $E/tools/notify_mail_attach.py "[exp256] 256 행렬 지표 완료" - >> $D/mail.log 2>&1
echo "=== 끝 $(date)"
