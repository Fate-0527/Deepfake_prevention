#!/bin/bash
# 1024 tau 격자: 중간(J·H 완료)과 최종(12칸 완료) 두 시점에 스왑→채점→육안그리드→메일.
# 프로세스 감시는 쓰지 않는다(pgrep 자기탐지). 산출물 개수로만 판단한다.
set -u
E=/data2/deepfake/exp256
R=$E/runs/tau_grid_1024
P=/home/deepfake/miniforge3/envs/instantid/bin/python
MAIL="$P $E/tools/notify_mail_attach.py"

count_all () {   # 12칸 보호본 총 장수
  local n=0
  for d in $E/runs/tau_vae_1024/out/main/V065 $E/runs/tau_vae_1024/out/main/V050 \
           $E/runs/tau_vae_1024/out/main/V035 $E/runs/tau_vae_1024/out/main/V020 \
           $E/runs/tau_id_1024/out/main/H_V65I15 $E/runs/tau_id_1024/out/main/J_V20I15 \
           $R/out/main/G_V65I40 $R/out/main/G_V20I40 $R/out/main/G_V35I15 \
           $R/out/main/G_V50I15 $R/out/main/G_V35I40 $R/out/main/G_V50I40; do
    n=$((n + $(ls $d/*.png 2>/dev/null | wc -l)))
  done
  echo $n
}
count_jh () {
  echo $(( $(ls $E/runs/tau_id_1024/out/main/H_V65I15/*.png 2>/dev/null|wc -l) \
         + $(ls $E/runs/tau_id_1024/out/main/J_V20I15/*.png 2>/dev/null|wc -l) ))
}

report_and_mail () {   # $1=단계이름  $2=제목  $3...=스왑할 칸
  local stage=$1 subj=$2; shift 2
  local O=$R/report_$stage; mkdir -p $O
  echo "[watch] $(date '+%m-%d %H:%M') $stage — 스왑 시작 ($*)"
  PYTHONNOUSERSITE=1 $P $R/grid_swaps.py "$@" >> $R/watch.log 2>&1
  echo "[watch] $(date '+%m-%d %H:%M') $stage — 채점·그리드"
  PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="" $P $R/grid_report.py $O >> $R/watch.log 2>&1
  local body=$O/summary.txt
  [ -f "$body" ] || { echo "요약 생성 실패. watch.log 확인." > $O/summary.txt; body=$O/summary.txt; }
  echo "[watch] $(date '+%m-%d %H:%M') $stage — 메일 발송"
  PYTHONNOUSERSITE=1 $P $E/tools/notify_mail_attach.py "$subj" "$body" $O/grid_*.png >> $R/watch.log 2>&1
}

echo "[watch] 시작 $(date)"
# ── 중간: J·H 8장 ──────────────────────────────────────────────────
while [ "$(count_jh)" -lt 8 ]; do sleep 300; done
echo "[watch] J·H 완료 $(date)"
report_and_mail interim "[exp256] 1024 tau 격자 중간 — τ_id 0.15 양끝 완료" \
                clean V065 V020 H_V65I15 J_V20I15

# ── 최종: 12칸 48장 ───────────────────────────────────────────────
while [ "$(count_all)" -lt 48 ]; do
  echo "[watch] $(date '+%m-%d %H:%M') 진행 $(count_all)/48"
  sleep 600
done
echo "[watch] 12칸 완료 $(date)"
report_and_mail final "[exp256] 1024 tau 격자 완료 — 12칸 육안 그리드"
echo "[watch] 종료 $(date)"
