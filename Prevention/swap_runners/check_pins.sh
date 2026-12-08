#!/bin/bash
# 핵심 파일 지문 검사. 실험 시작 전 실행. 08-31/09-04 무단 변경 사고 재발 방지.
PIN=/data2/deepfake/main_exp/file_pins.txt
FILES=(
  "/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap/pipeline_stable_diffusion_xl_instantid_inpaint.py"
  "/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners/swap_instantid_pair.py"
  "/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners/swap_inswapper_pair.py"
  "/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners/swap_ipadapter_pair.py"
  "/data2/deepfake/DeepFake_Prevention/Prevention/Face-Adapter/infer.py"
  "/data2/deepfake/DeepFake_Prevention/Prevention/no_prompt_image_edit/DiffSwap/pipeline.py"
)
BWF="~/Proactive_Defense/qwen_edit_attack/celeba_study/attack_ensemble_enc.py"
now () {
  for f in "${FILES[@]}"; do md5sum "$f" 2>/dev/null; done
  timeout 60 ssh -o ConnectTimeout=15 -p 2222 deepfake@BLACKWELL_HOST "md5sum $BWF" 2>/dev/null
}
if [ "${1:-check}" = "save" ]; then
  mkdir -p "$(dirname $PIN)"; now > $PIN; echo "지문 $(wc -l < $PIN)건 저장 -> $PIN"; exit 0
fi
[ -f $PIN ] || { echo "지문 파일 없음. 'check_pins.sh save' 먼저 실행"; exit 1; }
diff <(now) $PIN > /tmp/pin_diff.txt
if [ -s /tmp/pin_diff.txt ]; then
  cd /data2/deepfake/DeepFake_Prevention/Prevention/swap_runners
  python3 notify.py "[DeepFake] ⚠ 핵심 파일 변경 감지" "실험 시작 전 지문 검사에서 차이가 발견됐습니다.

$(cat /tmp/pin_diff.txt)

08-31 attack_ensemble.py / 09-04 InstantID 파이프라인과 같은 무단 변경일 수 있습니다.
결과를 신뢰하기 전에 확인이 필요합니다."
  echo "변경 감지:"; cat /tmp/pin_diff.txt; exit 2
fi
echo "지문 일치 — 변경 없음"
