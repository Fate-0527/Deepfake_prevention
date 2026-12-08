#!/bin/bash
# confirm20: 체크리스트 -> 파일럿 -> (통과) 본 실험 -> 메일
#         -> CIDR 측정(clean 재측정 + 3칸 스왑 + 채점) -> 3장 추정과 대조 -> 메일
set -u
E=/data2/deepfake/exp256
PY=/data2/cache/pipeline/envs/frscore/bin/python
CFG=$E/runs/confirm20/config.json
MODEL=${CIDR_MODEL:-klein9b}
L=$E/runs/chain_confirm20.log
log () { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$L"; }
mail () { $PY $E/tools/notify_mail.py "$1" - >> "$L" 2>&1; }
OUT=$($PY -c "import json;print(json.load(open('$CFG'))['out_root'])")

log "=== [confirm20] 파일럿 실행 ==="
$PY $E/run_cells.py "$CFG" pilot >> "$L" 2>&1

log "=== [confirm20] 파일럿 판정 ==="
if ! $PY $E/pilot_report.py "$CFG" >> "$L" 2>&1; then
  log "[confirm20] 파일럿 불통과 — 본 실험 금지"
  { echo "[confirm20] 파일럿 불통과. 본 실험을 실행하지 않았습니다."; echo;
    sed -n '/| 기준/,$p' $(ls -t $E/runs/confirm20/pilot_report_*.md | head -1);
  } | mail "[중단] exp256 confirm20 파일럿 불통과"
  exit 1
fi
log "[confirm20] 파일럿 통과 -> 본 실험 체크리스트"

if ! $PY $E/preflight.py "$CFG" main >> "$L" 2>&1; then
  log "[confirm20] 본 실험 체크리스트 불통과 — 중단"
  { echo "[confirm20] 본 실험 체크리스트 불통과."; echo; tail -40 "$L"; } \
    | mail "[중단] exp256 confirm20 본 체크리스트"
  exit 1
fi

log "[confirm20] 본 실험 시작 (4칸 x 20장, 감시자 + 메일 알림)"
setsid nohup bash $E/tools/watch_and_mail.sh "$CFG" main "[exp256] confirm20 본 실험 완료" \
    > /dev/null 2>&1 < /dev/null &
disown
bash $E/supervise.sh "$CFG" main >> "$L" 2>&1

if [ ! -f "$OUT/main/DONE" ]; then
  log "[confirm20] 본 실험이 DONE 없이 종료 — CIDR 로 넘어가지 않는다"
  exit 1
fi
log "[confirm20] 본 실험 완료 ($(cat "$OUT/main/DONE"))"

# ── CIDR 측정 ──────────────────────────────────────────────────────────────
# run_cidr_cells.py 는 clean 을 항상 먼저 돌린다 = 같은 20장으로 분모를 새로 잡는다.
log "=== [CIDR] 스왑 시작 ($MODEL) — 4칸 + clean, 20장 ==="
if ! $PY $E/run_cidr_cells.py "$CFG" main "$MODEL" >> "$L" 2>&1; then
  log "[CIDR] 스왑 일부 실패"
  { echo "[CIDR] 스왑이 일부 조건에서 실패했습니다. 채점은 가능한 칸만 수행합니다."; echo;
    tail -40 "$L"; } | mail "[주의] exp256 confirm20 CIDR 스왑 일부 실패"
fi
log "=== [CIDR] 채점 ==="
$PY $E/score_cidr_cells.py "$CFG" main "$MODEL" > $E/runs/confirm20/cidr_main.txt 2>&1

# 3장 추정과의 대조표
$PY - "$E" "$MODEL" > $E/runs/confirm20/vs_grid3.txt 2>&1 <<'PYEOF'
import json, sys
E, M = sys.argv[1], sys.argv[2]
try:
    g = json.load(open(f"{E}/runs/combo_grid/swaps/{M}/cidr_main.json"))
    c = json.load(open(f"{E}/runs/confirm20/swaps/{M}/cidr_main.json"))
except Exception as ex:
    print("대조 불가:", ex); raise SystemExit
for enc in ("ArcFace", "IR-SE50"):
    if enc not in g or enc not in c: continue
    print(f"=== {enc} ===")
    print(f"  clean ISM(=CIDR 천장)   3장 {g[enc]['clean']:.4f}  ->  20장 {c[enc]['clean']:.4f}")
    print(f"  {'칸':14s}{'3장':>9s}{'20장':>9s}{'차이':>9s}")
    for t, v in c[enc]["cells"].items():
        o = g[enc]["cells"].get(t)
        if not o: continue
        print(f"  {t:14s}{o['cidr']:9.3f}{v['cidr']:9.3f}{v['cidr']-o['cidr']:+9.3f}")
    print()
PYEOF

{ echo "confirm20 (4칸 x 20장, $MODEL) CIDR 측정이 끝났습니다."; echo;
  echo "--- 20장 결과 ---"; cat $E/runs/confirm20/cidr_main.txt; echo;
  echo "--- 3장 격자 추정과의 대조 ---"; cat $E/runs/confirm20/vs_grid3.txt; echo;
  echo "표본은 튜닝 풀(val/ids50.txt) 층화추출 20장이고 홀드아웃 150장은 제외했습니다."
  echo "clean 분모는 같은 20장으로 새로 쟀습니다."; } \
  | mail "[exp256] confirm20 CIDR 측정 완료"
log "=========== 체인 종료 ==========="
echo "CHAIN_CONFIRM20_DONE $(date)" >> "$L"
