#!/bin/bash
# t200 1단계 — 파일럿: 교체 1쌍(img00000296 ↔ img00029728)으로 전 단계를 한 번 돌린다.
#   P1 보호본 6종(DF-RAP·FS ε8·FS ε12·Initiative·Anti-Forgery·CMUA) — 원 명령 그대로(build_extra_baselines.sh·prot_cmua256)
#   P2 로컬 스왑 6모델 × 7조건(clean+6)  · DiffSwap 은 테스트셋 200쌍 clean 배치 1회(본 단계에서 나머지 조건)
#   P3 Blackwell DiT 4모델 × 7조건 (run_cidr_cells.py)
#   P4 표준 트리 병합(덮어쓰기 금지, 목록 기록) → 채점(score_t200.py) · 5열 그리드 → 메일
set -u
E=/data2/deepfake/exp256; T=$E/runs/t200; L=$T/logs/pilot.log
P=/data2/deepfake/DeepFake_Prevention/Prevention; RUN=$P/swap_runners
A1=$E/runs/a1_256gan; A2=$E/runs/a2_256diff
IID=$P/Instant/InstantID-faceswap; IIDPY=/data2/cache/pipeline/envs/instantid_official/bin/python
FS=/home/deepfake/miniforge3/envs/faceshield/bin; SIM=$HOME/miniforge3/envs/simswap/bin/python
PYF=/data2/cache/pipeline/envs/frscore/bin/python; MAILPY=$HOME/miniforge3/envs/instantid/bin/python
pyenv () { echo $HOME/miniforge3/envs/$1/bin/python; }
ID=img00000296; PAIRS=$T/lists/rep1_pairs.csv; IDS=$T/lists/rep1_ids.txt
BASE="dfrap fs8 fs12 init anti cmua"; CONDS="clean $BASE"
LOCAL6="simswap blendswap instantid uniface diffface diffswap"; DIT="klein9b klein4b qwen2511 qwen2509"
log () { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $L; }
srcdir () { [ "$1" = clean ] && echo "" || echo "$E/prot/celeba/$1"; }
T0=$(date +%s)
log "=== t200 파일럿 시작 ($ID) ==="
bash $P/swap_runners/check_pins.sh >> $L 2>&1 || { log "ABORT 지문 불일치"; exit 1; }

# ── P1 보호본 (GPU1) ─────────────────────────────────────────────────────────
for c in $BASE; do [ -e $E/prot/celeba/$c/$ID.png ] && { log "ABORT 보호본이 이미 있음: $c/$ID"; exit 1; }; done
mkdir -p $T/stage/rep1_src; [ -e $T/stage/rep1_src/$ID.png ] || ln $E/src256/celeba/$ID.png $T/stage/rep1_src/$ID.png
t0=$(date +%s)
for eps in 8 12; do
  RAW=$T/fs_raw/rep1_$eps; PORT=$((29640+eps))
  ( cd $P/iccv25_faceshield && CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 $FS/torchrun \
      --nproc_per_node=1 --nnodes=1 --master_addr=127.0.0.1 --master_port=$PORT --node_rank=0 \
      ddpwrapper.py --module 'attack' --seed 7730 \
      --model_path runwayml/stable-diffusion-v1-5 --vae_model_path stabilityai/sd-vae-ft-mse \
      --unet_config utils/unet/unet_config15.json \
      --pretrained_ip_adapter_path utils/unet/ip_adapter/ip-adapter_sd15.bin \
      --image_encoder_path h94/IP-Adapter \
      --pretrained_arcface50_path models/arcface50_checkpoint.tar \
      --pretrained_arcface100_path models/arcface100_checkpoint.tar \
      --save_path $RAW \
      --resize_shape 256 --proj_func l1 --attn_func l2 --attn_threshold 0.2 --arc_func cosine \
      --total_iter 30 --noise_clamp $eps --step_size 1 \
      --image_path $T/stage/rep1_src ) >> $T/logs/pilot_fs.log 2>&1
  f="$RAW/total_iter30/step_size1.0/noise_clamp$eps/[$ID]/protected.png"
  [ -f "$f" ] && cp "$f" $E/prot/celeba/fs$eps/$ID.png
done
for m in init anti; do
  env CUDA_VISIBLE_DEVICES=1 METHOD=$m SRC_DIR=$T/stage/rep1_src OUT_DIR=$E/prot/celeba/$m EPS=0.05 \
    $SIM $E/prot_baselines.py >> $T/logs/pilot_prot.log 2>&1
done
( cd $RUN && env CUDA_VISIBLE_DEVICES=1 PAIRS_CSV=$PAIRS OUT=$E/prot/celeba/dfrap $SIM $RUN/dfrap_batch.py ) >> $T/logs/pilot_prot.log 2>&1
env CUDA_VISIBLE_DEVICES= IDS_FILE=$IDS PYTHONNOUSERSITE=1 $PYF $T/prot_cmua256_ids.py >> $T/logs/pilot_prot.log 2>&1
miss=""; for c in $BASE; do [ -f $E/prot/celeba/$c/$ID.png ] || miss="$miss $c"; done
log "[P1] 보호본 $(( $(date +%s)-t0 ))초  누락:${miss:- 없음}"
[ -n "$miss" ] && { log "ABORT 보호본 누락"; exit 1; }

# ── P2 로컬 스왑 / P3 DiT — 병렬 ─────────────────────────────────────────────
run_gpu1 () {      # SimSwap → BlendSwap → InstantID → DiffSwap(clean, 200쌍 배치)
  local c SD O ST ts
  for c in $CONDS; do SD=$(srcdir $c); O=$T/swaps/simswap/$c; mkdir -p $O; ts=$(date +%s)
    ( cd $RUN && env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=1 PAIRS_CSV=$PAIRS OUT=$O ${SD:+SRC_OVERRIDE_DIR=$SD} \
        $(pyenv simswap) swap_simswap_pair.py ) >> $T/logs/pilot_simswap.log 2>&1
    log "[P2] simswap/$c $(ls $O | wc -l)장 $(( $(date +%s)-ts ))초"; done
  for c in $CONDS; do SD=$(srcdir $c); O=$T/swaps/blendswap/$c; ST=$T/stage/blendswap_rep1/$c; mkdir -p $O $ST; ts=$(date +%s)
    ( cd $RUN && env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=1 PAIRS_CSV=$PAIRS STAGE=$ST ${SD:+SRC_OVERRIDE_DIR=$SD} \
        $(pyenv instantid) $A1/prep_blendswap_pairs_det.py && \
      env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=1 STAGE=$ST OUT=$O $(pyenv blendface) swap_blendswap_pair.py ) >> $T/logs/pilot_blendswap.log 2>&1
    log "[P2] blendswap/$c $(ls $O | wc -l)장 $(( $(date +%s)-ts ))초"; done
  for c in $CONDS; do SD=$(srcdir $c); O=$T/swaps/instantid/$c; mkdir -p $O; ts=$(date +%s)
    ( cd $IID && env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=1 IID_SEED=0 PAIRS_CSV=$PAIRS OUT=$O ${SD:+SRC_OVERRIDE_DIR=$SD} \
        $IIDPY $A1/swap_instantid_pair_seed_fast.py ) >> $T/logs/pilot_instantid.log 2>&1
    log "[P2] instantid/$c $(ls $O | wc -l)장 $(( $(date +%s)-ts ))초"; done
  ts=$(date +%s); bash $T/diffswap_t200.sh 1 clean >> $T/logs/pilot_diffswap.log 2>&1
  log "[P2] diffswap/clean(200쌍 배치) $(ls $T/swaps/diffswap/clean | wc -l)장 $(( $(date +%s)-ts ))초"
}
run_gpu0 () {      # DiffFace (교체 1쌍 = 별도 조각, 조건마다 같은 조각)
  local c SD O ts
  for c in $CONDS; do SD=$( [ $c = clean ] && echo $E/src256/celeba || echo $E/prot/celeba/$c ); ts=$(date +%s)
    O=$T/work_dff/out_rep1_$c; rm -rf $O
    bash $RUN/swap_dfface_pair.sh $PAIRS $SD $O 0 >> $T/logs/pilot_diffface.log 2>&1
    mkdir -p $T/swaps/diffface/$c; mv $O/*.png $T/swaps/diffface/$c/ 2>/dev/null
    log "[P2] diffface/$c $(ls $T/swaps/diffface/$c | wc -l)장 $(( $(date +%s)-ts ))초"; done
}
run_cpu () {       # UniFace (facefusion env 는 CPU 로 돈다)
  local c SD O ts
  for c in $CONDS; do SD=$(srcdir $c); O=$T/swaps/uniface/$c; mkdir -p $O; ts=$(date +%s)
    ( cd $RUN && env PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 PAIRS_CSV=$PAIRS OUT=$O ${SD:+SRC_OVERRIDE_DIR=$SD} \
        $(pyenv facefusion) swap_uniface_pair.py ) >> $T/logs/pilot_uniface.log 2>&1
    log "[P2] uniface/$c $(ls $O | wc -l)장 $(( $(date +%s)-ts ))초"; done
}
run_dit () {       # Blackwell — run_cidr_cells 가 clean + 칸들을 돌린다
  local CFG=$T/dit_rep1/config.json m c
  for c in $BASE; do mkdir -p $T/dit_rep1/prot/main/$c; ln -f $E/prot/celeba/$c/$ID.png $T/dit_rep1/prot/main/$c/$ID.png; done
  $PYF - "$T" "$IDS" "$PAIRS" <<'PY'
import json, sys
T, IDS, PAIRS = sys.argv[1:4]
json.dump({"name": "t200_rep1", "out_root": f"{T}/dit_rep1/prot", "ids_file": IDS, "pairs_canon": PAIRS,
           "cells": [{"tag": c} for c in ("dfrap", "fs8", "fs12", "init", "anti", "cmua")],
           "pilot": {"cells": [], "ids_file": IDS}}, open(f"{T}/dit_rep1/config.json", "w"), ensure_ascii=False, indent=1)
PY
  for m in $DIT; do local ts=$(date +%s)
    $PYF $E/run_cidr_cells.py $CFG main $m >> $T/logs/pilot_dit.log 2>&1
    log "[P3] $m $(ls $T/dit_rep1/swaps/$m/*/$ID.png 2>/dev/null | wc -l)/7장 $(( $(date +%s)-ts ))초"; done
}
run_gpu1 & G1=$!; run_gpu0 & G0=$!; run_cpu & C0=$!; run_dit & D0=$!
wait $G1 $G0 $C0 $D0

# ── P4 병합 · 채점 · 그리드 · 메일 ───────────────────────────────────────────
M=$T/merged_files_pilot.txt; : > $M; bad=0
put () { if [ -e "$2" ]; then cmp -s "$1" "$2" || { log "  ⚠ 병합 대상에 다른 파일이 이미 있음: $2"; bad=1; }
         else mkdir -p "$(dirname $2)"; cp "$1" "$2"; echo "$2" >> $M; fi; }
for c in $CONDS; do
  for m in simswap blendswap instantid; do f=$T/swaps/$m/$c/$ID.png; [ -f $f ] && put $f $A1/swaps/$m/$c/$ID.png || { log "  누락 $m/$c"; bad=1; }; done
  for m in uniface diffface; do f=$T/swaps/$m/$c/$ID.png; [ -f $f ] && put $f $A2/swaps/$m/$c/$ID.png || { log "  누락 $m/$c"; bad=1; }; done
  for m in $DIT; do f=$T/dit_rep1/swaps/$m/$c/$ID.png; [ -f $f ] && put $f $E/swaps/celeba/$c/$m/$ID.png || { log "  누락 $m/$c"; bad=1; }; done
done
[ -f $T/swaps/diffswap/clean/$ID.png ] || { log "  누락 diffswap/clean"; bad=1; }
log "[P4] 표준 트리 병합 $(wc -l < $M)장 (목록 $M)"

S=$T/score_pilot; mkdir -p $S; k=0
for m in simswap blendswap uniface instantid diffswap diffface qwen2509 qwen2511 klein4b klein9b; do
  env CUDA_VISIBLE_DEVICES= IDS_FILE=$IDS SCORE_THREADS=2 OMP_NUM_THREADS=2 OMP_WAIT_POLICY=PASSIVE PYTHONNOUSERSITE=1 \
    taskset -c $((2*k)),$((2*k+1)) $PYF -I $T/score_t200.py swap $S/$m.csv $m > $S/log_$m.txt 2>&1 &
  k=$((k+1)); done
env CUDA_VISIBLE_DEVICES= IDS_FILE=$IDS SCORE_THREADS=2 PYTHONNOUSERSITE=1 taskset -c 20,21 $PYF -I $T/score_t200.py prot $S/prot.csv > $S/log_prot.txt 2>&1 &
wait
$PYF - "$S" > $S/summary.txt 2>&1 <<'PY'
import csv, glob, sys, os
S = sys.argv[1]; C = ["clean", "dfrap", "fs8", "fs12", "init", "anti", "cmua"]
print("모델        조건    ISM(IR-SE50)  CIDR   ArcF   VGG    2줄PSNR")
for f in sorted(glob.glob(f"{S}/*.csv")):
    if f.endswith("prot.csv"): continue
    R = {r["cond"]: r for r in csv.DictReader(open(f))}
    org = float(R["clean"]["irse_loss"]) if R.get("clean", {}).get("exists") == "1" else None
    for c in C:
        r = R.get(c)
        if not r or r["exists"] != "1": print(f"{r['model'] if r else os.path.basename(f)[:-4]:10s} {c:6s}  (없음)"); continue
        L = float(r["irse_loss"]); cid = "" if (c == "clean" or org is None) else f"{max(0, 1-org/L) if L else 0:.3f}"
        print(f"{r['model']:10s} {c:6s}  {1-L:.3f}        {cid:6s} {float(r['arc_sp']):.3f}  {float(r['vgg_sp']):.3f}  {r['psnr_cc'] and float(r['psnr_cc']) or '':}")
print("\n0줄 (소스 vs 보호본)")
for r in csv.DictReader(open(f"{S}/prot.csv")):
    print(f"  {r['cond']:6s} PSNR {float(r['psnr']):.2f}  SSIM {float(r['ssim']):.4f}  LPIPS {float(r['lpips']):.4f}  L2 {float(r['l2']):.3f}  L∞ {float(r['linf']):.0f}")
PY

GS=$T/stage/grid_rep1; rm -rf $GS
for m in simswap blendswap uniface instantid diffswap diffface qwen2509 qwen2511 klein4b klein9b; do for c in $CONDS; do
  case $m in simswap|blendswap|instantid) f=$A1/swaps/$m/$c/$ID.png;; uniface|diffface) f=$A2/swaps/$m/$c/$ID.png;;
             diffswap) f=$T/swaps/diffswap/$c/$ID.png;; *) f=$E/swaps/celeba/$c/$m/$ID.png;; esac
  mkdir -p $GS/$m/$c; [ -e $f ] && ln -s $f $GS/$m/$c/$ID.png; done; done
$(pyenv comfy) $E/tools/make_grid5.py --preset main --ids $ID --rows model \
  --models simswap,uniface,blendswap,diffface,diffswap,instantid,qwen2509,qwen2511,klein4b,klein9b \
  --conds "dfrap:DF-RAP,fs8:FaceShield ε8,fs12:FaceShield ε12,init:Initiative,cmua:CMUA,anti:Anti-Forgery" \
  --swap "$GS/{model}/{cond}/{id}.png" --out $T/grids/pilot >> $L 2>&1
mkdir -p $T/grids/pilot_mail
$PYF -c "
import glob, os
from PIL import Image
for p in glob.glob('$T/grids/pilot/*.png'):
    im = Image.open(p).convert('RGB'); im = im.resize((im.width//2, im.height//2), Image.LANCZOS)
    im.save('$T/grids/pilot_mail/' + os.path.basename(p)[:-4] + '.jpg', quality=85)
"
{ echo "t200 1단계(파일럿) 완료 — 교체 1쌍 img00000296 ↔ img00029728, 소요 $(( ($(date +%s)-T0)/60 ))분"
  echo "판정: $([ $bad = 0 ] && echo '자동 점검 통과 (보호본 6종·스왑 63장·DiffSwap clean 배치 200장, 병합 충돌 없음)' || echo '⚠ 자동 점검 실패 — 로그 확인 필요')"
  echo "DiffSwap 보호본 조건 6종은 본 단계(테스트셋 200쌍 배치)에서 만든다."; echo
  cat $S/summary.txt; echo; echo "로그: $L"; echo "그리드(행=모델, 조건별): $T/grids/pilot/"
} > $T/logs/pilot_mail.txt
PYTHONNOUSERSITE=1 $MAILPY $E/tools/notify_mail_attach.py "[exp256] t200 1단계 파일럿 완료$([ $bad = 0 ] || echo ' ⚠확인필요')" \
  $T/logs/pilot_mail.txt $T/grids/pilot_mail/*.jpg >> $T/logs/mail.log 2>&1
log "=== 파일럿 종료 (bad=$bad, $(( ($(date +%s)-T0)/60 ))분) ==="
[ $bad = 0 ] && date > $T/PILOT_DONE
exit $bad
