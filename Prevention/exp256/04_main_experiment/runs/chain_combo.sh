#!/bin/bash
# combo_grid: 체크리스트 -> 파일럿 -> (통과) 본 실험 -> 메일
#          -> CIDR 선별 측정(스왑 + 채점) -> 메일
set -u
E=/data2/deepfake/exp256
PY=/data2/cache/pipeline/envs/frscore/bin/python
CFG=$E/runs/combo_grid/config.json
MODEL=${CIDR_MODEL:-klein9b}
L=$E/runs/chain_combo.log
log () { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$L"; }
mail () { $PY $E/tools/notify_mail.py "$1" - >> "$L" 2>&1; }
OUT=$($PY -c "import json;print(json.load(open('$CFG'))['out_root'])")

log "=== [combo_grid] 파일럿 실행 ==="
$PY $E/run_cells.py "$CFG" pilot >> "$L" 2>&1

log "=== [combo_grid] 파일럿 판정 ==="
if ! $PY $E/pilot_report.py "$CFG" >> "$L" 2>&1; then
  log "[combo_grid] 파일럿 불통과 — 본 실험 금지"
  { echo "[combo_grid] 파일럿 불통과. 본 실험을 실행하지 않았습니다."; echo;
    sed -n '/| 기준/,$p' $(ls -t $E/runs/combo_grid/pilot_report_*.md | head -1);
  } | mail "[중단] exp256 combo_grid 파일럿 불통과"
  exit 1
fi
log "[combo_grid] 파일럿 통과 -> 본 실험 체크리스트"

if ! $PY $E/preflight.py "$CFG" main >> "$L" 2>&1; then
  log "[combo_grid] 본 실험 체크리스트 불통과 — 중단"
  { echo "[combo_grid] 본 실험 체크리스트 불통과."; echo; tail -40 "$L"; } \
    | mail "[중단] exp256 combo_grid 본 체크리스트"
  exit 1
fi

log "[combo_grid] 본 실험 시작 (감시자 + 메일 알림)"
setsid nohup bash $E/tools/watch_and_mail.sh "$CFG" main "[exp256] combo_grid 본 실험 완료" \
    > /dev/null 2>&1 < /dev/null &
disown
bash $E/supervise.sh "$CFG" main >> "$L" 2>&1

if [ ! -f "$OUT/main/DONE" ]; then
  log "[combo_grid] 본 실험이 DONE 없이 종료 — CIDR 로 넘어가지 않는다"
  exit 1
fi
log "[combo_grid] 본 실험 완료 ($(cat "$OUT/main/DONE"))"

# ── CIDR 선별 측정 ─────────────────────────────────────────────────────────
# 3장 측정이라 칸 사이 순위 확정용이 아니라 방어 경향 파악용이다.
log "=== [CIDR] 스왑 시작 ($MODEL) — 25칸 + clean ==="
if ! $PY $E/run_cidr_cells.py "$CFG" main "$MODEL" >> "$L" 2>&1; then
  log "[CIDR] 스왑 일부 실패"
  { echo "[CIDR] 스왑이 일부 조건에서 실패했습니다. 채점은 가능한 칸만 수행합니다."; echo;
    tail -40 "$L"; } | mail "[주의] exp256 CIDR 스왑 일부 실패"
fi
log "=== [CIDR] 채점 ==="
$PY $E/score_cidr_cells.py "$CFG" main "$MODEL" > $E/runs/combo_grid/cidr_main.txt 2>&1
{ echo "combo_grid 25칸 CIDR 선별 측정이 끝났습니다 (모델 $MODEL, 이미지 3장)."; echo;
  echo "[주의] 3장은 선별용입니다. 칸 사이 순위는 이 수치로 확정하지 말고,"
  echo "       육안 경계선과 겹쳐 후보를 좁힌 뒤 20장으로 재생성해 다시 재십시오."; echo;
  cat $E/runs/combo_grid/cidr_main.txt; } | mail "[exp256] combo_grid CIDR 선별 측정 완료"
log "=========== 체인 종료 ==========="
echo "CHAIN_COMBO_DONE $(date)" >> "$L"
