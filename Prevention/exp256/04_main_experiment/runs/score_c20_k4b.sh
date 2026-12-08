#!/bin/bash
# klein4b 만 추가로 채점하고 3모델 결과(c20x3)와 CSV 를 합친다.
# 지표는 논문 표 1·2·3 에 있는 것만 낸다: PSNR·SSIM·LPIPS / L2 / ISM / CIDR.
# score_vs_clean.py(DCR·DSR)는 논문에 없는 지표라 쓰지 않는다 (2026-11-02 사용자 지시).
set -u
E=/data2/deepfake/exp256
PY=/data2/cache/pipeline/envs/frscore/bin/python
L=$E/logs/score_c20_k4b.log
log () { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$L"; }
log "klein4b 채점 시작"
$PY $E/score_swap.py $E/runs/confirm20/ids_main.txt klein4b --tag c20k4b >> "$L" 2>&1
log "채점 끝 -> 병합"
for f in disrupt identity; do
  a=$E/results/c20x3_$f.csv; b=$E/results/c20k4b_$f.csv; o=$E/results/c20all_$f.csv
  if [ -f "$a" ] && [ -f "$b" ]; then
    head -1 "$a" > "$o"; grep -v ",평균," "$a" | tail -n +2 >> "$o"; grep -v ",평균," "$b" | tail -n +2 >> "$o"
    log "  -> $o ($(($(wc -l < "$o")-1))행)"
  else
    log "  !! $f 병합 실패 (a=$([ -f "$a" ] && echo o || echo x) b=$([ -f "$b" ] && echo o || echo x))"
  fi
done
log "=== 4모델 완료 ==="
