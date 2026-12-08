#!/bin/bash
# 팔 A(지터)·팔 B(τ_id 사다리)가 끝나면 지표를 계산해서 메일로 보낸다.
# 메인 실험(main_c065)은 chain_main_c065.sh 가 자체 알림을 갖고 있어 여기서 안 건드린다.
#   사용: nohup setsid runs/watch_arms.sh &
set -u
E=/data2/deepfake/exp256
PY=/data2/cache/pipeline/envs/frscore/bin/python
L=$E/logs/watch_arms.log
log () { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> "$L"; }
mail () { $PY $E/tools/notify_mail.py "$1" - >> "$L" 2>&1; }

IDS=$E/runs/combo_grid/ids_main.txt      # 두 팔이 같은 3장을 쓴다

# 팔 이름 -> (출력루트, 칸들)
report () {          # $1=팔이름 $2=out_root $3...=칸태그
  local arm=$1 root=$2; shift 2
  local qx=() sx=() cells=("$@")
  for c in "${cells[@]}"; do qx+=("--extra=$c=$root/main/$c"); sx+=("--extra=$c=$root/main/$c/{i}.png"); done
  log "[$arm] 채점 시작: ${cells[*]}"
  $PY $E/score_quality.py  "$IDS" "${qx[@]}" --only --tag "qual_$arm"   >> "$L" 2>&1
  $PY $E/score_src_eval.py "$IDS" "${sx[@]}" --tag "srceval_$arm" >> "$L" 2>&1
  { echo "$arm 완료 — 이미지 3장, 칸 ${cells[*]}"
    echo
    echo "=== 보호본 화질 (원본 ↔ 보호본) ==="
    sed -n '3,40p' "$E/results/qual_$arm.md" 2>/dev/null || cat "$E/results/qual_$arm.csv" 2>/dev/null
    echo
    echo "=== 평가자 기준 소스 신원 유사도 s_eval (낮을수록 가려짐) ==="
    cat "$E/results/srceval_$arm.md" 2>/dev/null
    echo
    echo "비교 기준:  FaceShield e12  ArcF 0.7254 / VGGF 0.6552 (kps 5.80px)"
    echo "            Ours τ0.70/0.65 ArcF 0.8012 / VGGF 0.9590 (kps 0.33px)  ← 20장 기준"
    echo
    echo "주의: 3장이고 실행 간 L2 흔들림이 약 4% 다. 칸 사이 작은 차이는 신뢰하지 말 것."
    echo "로그: $L"
  } | mail "[exp256] $arm 완료"
  log "[$arm] 메일 발송"
}

log "=== 감시 시작 ==="
A_DONE=0; B_DONE=0
while [ $A_DONE = 0 ] || [ $B_DONE = 0 ]; do
  if [ $A_DONE = 0 ] && [ -f "$E/runs/jitter_pilot/out/main/DONE" ]; then
    A_DONE=1; report "팔A-지터" "$E/runs/jitter_pilot/out" J0 J2
  fi
  if [ $B_DONE = 0 ] && [ -f "$E/runs/tau_id_deep/out/main/DONE" ]; then
    B_DONE=1; report "팔B-tau사다리" "$E/runs/tau_id_deep/out" T050 T035 T030 T015 T000
  fi
  [ $A_DONE = 1 ] && [ $B_DONE = 1 ] && break
  sleep 300
done
log "=== 두 팔 모두 완료 ==="
{ echo "팔 A·B 모두 끝났습니다. 각 팔의 수치는 앞선 메일 두 통에 있습니다."
  echo
  echo "다음 단계 후보:"
  echo " 1. 이긴 설정으로 20장 확인 실험 (보호본 10 GPU시간 + 스왑 약 3시간) -> 표 1~4 전부"
  echo " 2. 사다리가 0.00 까지 육안에 안 보이면 음수(-0.15, -0.30)로 연장"
  echo " 3. 팔 A·B 가 둘 다 효과 있으면 합친 설정 검증"
  echo
  echo "메인 200장 실험은 별도로 진행 중이며 자체 알림이 걸려 있습니다."
} | mail "[exp256] 팔 A·B 전체 완료"
