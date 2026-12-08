#!/bin/bash
# 육안 판정 그리드 일괄 생성. 결론은 지표가 아니라 그리드로 낸다.
# 각 실험이 끝나는 대로 해당 그리드를 만들어, 자고 일어나면 다 준비돼 있게 한다.
set -u
E=/data2/deepfake/exp256
PY=/data2/cache/pipeline/envs/frscore/bin/python
SID=$(cat $E/one/id_hard.txt)
G () { $PY $E/make_c_grid.py --sid $SID --src $E/pilot/src256 "$@"; }

# ── 1. 가혹 이미지 c 축 (400 / 800 스텝) ───────────────────────────────
until [ -f $E/logs/HARD_DONE ]; do sleep 30; done
echo "[grid] HARD 그리드 생성 $(date '+%H:%M')"
G --out $E/results/G1_c축_400스텝.png \
  --title "① c 축 — img00024711, tau 0.95/-0.12, 400스텝, 고정 c (bsearch=0), seed 1" \
  "c 4=$E/one/hard/st400_c4"   "c 6=$E/one/hard/st400_c6"   "c 8=$E/one/hard/st400_c8" \
  "c 10=$E/one/hard/st400_c10" "c 12=$E/one/hard/st400_c12" "c 14=$E/one/hard/st400_c14" \
  "c 16=$E/one/hard/st400_c16" "c 20=$E/one/hard/st400_c20" "c 25=$E/one/hard/st400_c25" \
  "c 32=$E/one/hard/st400_c32" 2>&1 | tail -2
G --out $E/results/G2_c축_800스텝.png \
  --title "② c 축 — img00024711, tau 0.95/-0.12, 800스텝, 고정 c (bsearch=0), seed 1" \
  "c 6=$E/one/hard/st800_c6"   "c 8=$E/one/hard/st800_c8"   "c 10=$E/one/hard/st800_c10" \
  "c 12=$E/one/hard/st800_c12" "c 16=$E/one/hard/st800_c16" 2>&1 | tail -2

# ── 2. bounded vs 무제약, 스텝 사다리 (핵심 가설) ──────────────────────
until [ -f $E/logs/C2_DONE ]; do sleep 30; done
echo "[grid] C 맞대결 그리드 생성 $(date '+%H:%M')"
G --out $E/results/G3_bounded_vs_무제약.png \
  --title "③ 핵심 — bounded(L∞≤8) vs 무제약, tau 0.71/-0.12 동일, r50 단독, 같은 이미지. 무제약은 c 이진탐색" \
  "b 200=$E/tau/G2"  "무 200=$E/one/c2/ub_s200" \
  "b 400=$E/tau/G1"  "무 400=$E/one/c2/ub_s400" \
  "b 800=$E/tau/G3"  "무 800=$E/one/c1/ub_t71" \
  "b 1600=$E/tau/G4" "무 1600=$E/one/c2/ub_s1600" \
  "b 3200=$E/tau/G5" "무 3200=$E/one/c2/ub_s3200" 2>&1 | tail -2
# 스텝 사다리만 따로 (무제약 단독 — 스텝이 노이즈를 지우는가)
G --out $E/results/G4_무제약_스텝사다리.png \
  --title "④ 무제약 단독 스텝 효과 — tau 0.71/-0.12 고정, c 는 이진탐색이 결정" \
  "200=$E/one/c2/ub_s200" "400=$E/one/c2/ub_s400" "800=$E/one/c1/ub_t71" \
  "1600=$E/one/c2/ub_s1600" "3200=$E/one/c2/ub_s3200" 2>&1 | tail -2

# ── 3. 2차원 tau 격자 — tau_id 행별로 한 장씩 ─────────────────────────
until [ -f $E/logs/A_DONE ]; do sleep 30; done
echo "[grid] A tau 격자 생성 $(date '+%H:%M')"
for TI in m012 000 015 028 040; do
  case $TI in m012) L="-0.12";; 000) L="0.00";; 015) L="0.15";; 028) L="0.28";; 040) L="0.40";; esac
  G --out $E/results/G5_tau_id_$TI.png \
    --title "⑤ tau_id = $L 고정, tau_vae 를 0.70 -> 1.05(사실상 끔) 로. 800스텝, c 는 이진탐색" \
    "vae 0.70=$E/one/a/v070_i$TI" "vae 0.85=$E/one/a/v085_i$TI" \
    "vae 0.95=$E/one/a/v095_i$TI" "vae 1.05(끔)=$E/one/a/v105_i$TI" 2>&1 | tail -2
done
# tau_vae 0.95 고정하고 tau_id 축 (TH=0.28 이 동일인 판정선)
G --out $E/results/G6_tau_id축.png \
  --title "⑥ tau_vae 0.95 고정, tau_id 축. TH=0.28 이 score_all.py 의 동일인 판정선" \
  "id -0.12=$E/one/a/v095_im012" "id 0.00=$E/one/a/v095_i000" \
  "id 0.15=$E/one/a/v095_i015" "id 0.28=$E/one/a/v095_i028" \
  "id 0.40=$E/one/a/v095_i040" 2>&1 | tail -2

touch $E/logs/GRIDS_DONE
echo "GRIDS_DONE $(date)"
