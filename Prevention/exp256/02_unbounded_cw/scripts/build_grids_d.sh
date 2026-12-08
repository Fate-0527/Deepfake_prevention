#!/bin/bash
# D 실험 육안 판정 그리드. tex_mask 는 PSNR 이 나빠지면서 눈에는 좋아질 수 있으므로
# 반드시 그리드로 판정한다.
set -u
E=/data2/deepfake/exp256
PY=/data2/cache/pipeline/envs/frscore/bin/python
SID=$(cat $E/one/id_hard.txt)
G () { $PY $E/make_c_grid.py --sid $SID --src $E/pilot/src256 "$@"; }
until [ -f $E/logs/D_G0 ] && [ -f $E/logs/D_G1 ]; do sleep 30; done

echo "[grid] D 그리드 생성 $(date '+%H:%M')"
# tex_mask 축 — 제안 운영점(판정선 0.28)
G --out $E/results/G8_texmask_id028.png \
  --title "⑧ tex_mask 축 @ tau_id 0.28(판정선). 제약은 그대로 — 섭동만 평탄한 피부에서 질감 쪽으로 재배치. PSNR 이 내려가도 눈에는 좋아질 수 있다" \
  "lam 0(현행)=$E/one/a/v095_i028" "lam 0.01=$E/one/d/tm001_i028" \
  "lam 0.02=$E/one/d/tm002_i028" "lam 0.05=$E/one/d/tm005_i028" \
  "lam 0.10=$E/one/d/tm010_i028" 2>&1 | tail -2
# tex_mask 축 — 현행 운영점
G --out $E/results/G9_texmask_idm012.png \
  --title "⑨ tex_mask 축 @ tau_id -0.12(현행). tex_mask 가 운영점과 무관하게 먹히는지 확인" \
  "lam 0(현행)=$E/one/a/v095_im012" "lam 0.01=$E/one/d/tm001_im012" \
  "lam 0.02=$E/one/d/tm002_im012" "lam 0.05=$E/one/d/tm005_im012" \
  "lam 0.10=$E/one/d/tm010_im012" 2>&1 | tail -2
# tau_id 전 구간 — 노이즈가 완전히 사라지는 끝을 본다
G --out $E/results/G10_tau_id_전구간.png \
  --title "⑩ tau_id 전 구간 @ tau_vae 0.95, 800스텝, c 는 이진탐색. TH=0.28 이 동일인 판정선" \
  "id -0.12=$E/one/a/v095_im012" "id 0.00=$E/one/a/v095_i000" \
  "id 0.15=$E/one/a/v095_i015" "id 0.28=$E/one/a/v095_i028" \
  "id 0.40=$E/one/a/v095_i040" "id 0.55=$E/one/d/ti055" \
  "id 0.70=$E/one/d/ti070" 2>&1 | tail -2
touch $E/logs/GRIDS_D_DONE
echo "GRIDS_D_DONE $(date)"
