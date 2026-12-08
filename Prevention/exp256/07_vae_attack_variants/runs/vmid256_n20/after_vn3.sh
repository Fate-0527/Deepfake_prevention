#!/bin/bash
# vmid256_n20 (본실험 20장) — vmid256_p1/after_vm2.sh 복사본(경로·장수·표 폴더 n20·GAN/Diff 대기 상한 30시간만 바꿈).
# [파일럿 설명] vmid256_p1 — 공격 DONE 뒤: DiT 스왑(Blackwell, run_cidr_cells: klein9b → klein4b → qwen2511 → qwen2509; clean 은 T5·t5fill 사본이라 건너뜀,
#   게이트 = 원격 빈 메모리 ≥ 모델별 필요량 — 11-17 사용자 지시 "공간 남으면 중복으로". 원격 스왑끼리는 run_cidr_cells 의 flock 이 줄 세운다)
# → GAN·Diff 작업자(swap_vm.sh 0·1·cpu) 종료 대기 → 채점(score_vm, CPU) → 표(cmp10_vmid/p1: qwen·flux 각 FS12 + 4칸, all = 요약용)
# → 요약(summarize_vm: 칸별 FS12 승패·요인별 효과·인식률) → 그리드(모델마다 행 = FS12 + 8칸, 5열) → 메일.
# [after_vm2.sh = after_vm.sh + DiT 모델마다 tools/polite_wait_bw.py 양보(11-17 02:50, 다른 세션 체인이 Blackwell 0개를 기다려 막히는 것 방지). after_vm.sh 는 시작 전 대기 단계에서 내가 멈춤]
# [after_vn2.sh = after_vn.sh + jpegs 첫 인자 x 복구(11-17 05:25 — 파일럿에서 메일 그리드 JPEG 가 빠진 버그; fxid 원본은 "jpegs x <폴더> ..." 규약). after_vn.sh 는 DONE 대기 단계에서 내가 멈춤]
# [after_vn3.sh = after_vn2.sh + 'DONE' 줄 건수 세기를 공격 줄만으로 한정(11-17 05:40 — '원격 준비 완료' 줄이 섞여 1건 더 세고 viol>0 1건으로 잘못 찍힘). after_vn2.sh 는 DONE 대기 단계에서 내가 멈춤]
# fxid256_n6/after_fi.sh 를 고친 복사본. 출력이 이미 있으면 각 스크립트가 거부한다(덮어쓰기 없음).
set -u
E=/data2/deepfake/exp256; R=$E/runs/vmid256_n20; CFG=$R/config.json; RES=$E/results; D=$RES/vmid256_n20; C10=$RES/cmp10_vmid
PY=/data2/cache/pipeline/envs/frscore/bin/python; MPY=/home/deepfake/miniforge3/envs/instantid/bin/python
CPY=/home/deepfake/miniforge3/envs/comfy/bin/python
MODELS="simswap blendswap uniface instantid diffswap diffface qwen2509 qwen2511 klein4b klein9b"
DIT="klein9b klein4b qwen2511 qwen2509"
IDS=$(tr '\n' ',' < $R/ids_main.txt | sed 's/,$//')
LOG=$R/logs/after_vn.log
log () { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $LOG; }
last_mark () { grep -E "=== swap_vn (시작|종료)" "$1" 2>/dev/null | tail -1 | grep -q "종료"; }
inflight () { local n=0 L b m c s
  for L in $R/locks/*__*__*; do [ -d "$L" ] || continue
    b=$(basename $L); m=${b%%__*}; s=${b##*__}; c=${b#*__}; c=${c%__*}
    [ -s $R/swaps/$m/$c/$s.png ] && continue
    [ "$(cat $R/locks/fails_$b 2>/dev/null || echo 0)" -ge 3 ] && continue
    n=$((n+1)); done; echo $n; }
bw_free () { ssh -o ConnectTimeout=20 -p 2222 deepfake@BLACKWELL_HOST 'nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0' </dev/null 2>/dev/null; }
need () { case $1 in qwen*) echo 66000;; klein9b) echo 40000;; *) echo 24000;; esac; }   # MiB — bf16 전체 GPU 적재(transformer+text encoder) 추정 + 여유
jpegs () { mkdir -p $2; $PY -I -c "
import sys, os
from PIL import Image
for p in sys.argv[2:]:
    im = Image.open(p).convert('RGB'); im = im.resize((im.width * 3 // 4, im.height * 3 // 4), Image.LANCZOS)
    im.save(os.path.join(sys.argv[1], os.path.basename(p)[:-4] + '.jpg'), quality=82)
" "$2" "${@:3}"; }
log "=== 후속 체인 대기 (PID $$) — out/main/DONE ==="
until [ -f $R/out/main/launcher.pid ]; do sleep 60; done
LP=$(cat $R/out/main/launcher.pid)
until [ -f $R/out/main/DONE ]; do
  if ! kill -0 "$LP" 2>/dev/null; then sleep 20; [ -f $R/out/main/DONE ] && break
    log "공격 러너(PID $LP)가 DONE 없이 종료 — 멈춤 (out/main/run.log 확인)"; exit 1; fi
  sleep 60
done
log "공격 DONE — $(grep -cE '\] [QF][MN][RI]/img[0-9]+ 완료 ' $R/out/main/run.log)건 새로 + 파일럿 반입 8건, viol>0: $(grep -E '\] [QF][MN][RI]/img[0-9]+ 완료 ' $R/out/main/run.log | grep -vc 'viol 0.0000')건"
for m in $DIT; do
  PYTHONNOUSERSITE=1 $PY -I $E/tools/polite_wait_bw.py vmid256_ $LOG >/dev/null 2>&1   # 다른 체인이 Blackwell 을 기다리면 그 DiT 끝까지 양보
  until fr=$(bw_free); [[ "$fr" =~ ^[0-9]+$ ]] && [ "$fr" -ge "$(need $m)" ]; do log "Blackwell 빈 메모리 ${fr:-?}MiB < $(need $m) ($m) — 3분 뒤 재확인"; sleep 180; done
  t0=$(date +%s)
  PYTHONNOUSERSITE=1 $PY $E/run_cidr_cells.py $CFG main $m >> $LOG 2>&1
  log "$m 종료 rc=$? $(( ($(date +%s)-t0)/60 ))분, 출력 $(ls $R/swaps/$m/*/*.png 2>/dev/null | wc -l)개 (clean 사본 20 + 8칸 × 20장 = 180)"
done
log "DiT 끝"
T0=$(date +%s)
until last_mark $R/logs/swap_vn_0.log && last_mark $R/logs/swap_vn_1.log && last_mark $R/logs/swap_vn_cpu.log && [ "$(inflight)" -eq 0 ]; do
  [ $(( $(date +%s) - T0 )) -gt 108000 ] && { log "GAN·Diff 스왑 30시간 넘게 미완 — 중단"; exit 1; }
  sleep 120
done
log "GAN·Diff 스왑 종료 — 채점"
cd $R; mkdir -p $D
CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 SCORE_THREADS=4 $PY -I score_vn.py test >> $R/logs/score_test.log 2>&1
log "채점기 골든·경로 검사: $(grep -E '^(ALL PASS|FAIL)$' $R/logs/score_test.log | tail -1) (logs/score_test.log)"
CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 SCORE_THREADS=3 $PY -I score_vn.py prot $D/prot.csv >> $R/logs/score_prot.log 2>&1 &
for m in $MODELS; do
  CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 SCORE_THREADS=2 $PY -I score_vn.py swap $D/swap_$m.csv $m >> $R/logs/score_$m.log 2>&1 &
done
wait
for f in prot $(for m in $MODELS; do echo swap_$m; done); do [ -f $D/$f.csv ] || { log "채점 산출 없음: $f.csv — 중단"; exit 1; }; done
log "채점 완료 — 표"
mkdir -p $C10/n20/qwen $C10/n20/flux $C10/n20/all
cd $C10
VM_RUN=vmid256_n20 PYTHONNOUSERSITE=1 $PY -I build_metrics.py $IDS $C10/n20/qwen/metrics.json fs12,qmr,qmi,qnr,qni >> $LOG 2>&1 &&
VM_RUN=vmid256_n20 PYTHONNOUSERSITE=1 $PY -I build_metrics.py $IDS $C10/n20/flux/metrics.json fs12,fmr,fmi,fnr,fni >> $LOG 2>&1 &&
VM_RUN=vmid256_n20 PYTHONNOUSERSITE=1 $PY -I build_metrics.py $IDS $C10/n20/all/metrics.json fs12,qmr,qmi,qnr,qni,fmr,fmi,fnr,fni >> $LOG 2>&1 &&
$CPY make_tables.py $C10/n20/qwen "본실험 20장(T5 검증 20장) — Qwen VAE τ.35 4칸 vs FaceShield ε12" >> $LOG 2>&1 &&
$CPY make_tables.py $C10/n20/flux "본실험 20장(T5 검증 20장) — FLUX VAE τ.10 4칸 vs FaceShield ε12" >> $LOG 2>&1 &&
VM_RUN=vmid256_n20 PYTHONNOUSERSITE=1 $CPY summarize_vm.py $C10/n20/all/metrics.json $C10/n20/summary >> $LOG 2>&1 || { log "표·요약 실패"; exit 1; }
log "표·요약 완료 — 그리드"
CONDS="fs12:FaceShield ε12,QMR:Qwen·마스크·r50,QMI:Qwen·마스크·IRSE,QNR:Qwen·해제·r50,QNI:Qwen·해제·IRSE,FMR:FLUX·마스크·r50,FMI:FLUX·마스크·IRSE,FNR:FLUX·해제·r50,FNI:FLUX·해제·IRSE"
for m in $MODELS; do
  case $m in simswap|blendswap|instantid) FS="{E}/runs/a1_256gan/swaps/{model}/{cond}/{id}.png";;
             uniface|diffswap|diffface) FS="{E}/runs/a2_256diff/swaps/{model}/{cond}/{id}.png";;
             *) FS="{E}/swaps/celeba/{cond}/{model}/{id}.png";; esac
  $PY -I $E/tools/make_grid5.py --preset runlocal --run vmid256_n20 --swap "{R}/swaps/{model}/{cond}/{id}.png" \
    --prot-override 'fs12={E}/prot/celeba/{cond}/{id}.png' --swap-override "fs12=$FS" \
    --ids $R/ids_main.txt --rows cond --models $m --conds "$CONDS" --out $R/grids/by_model --tag vm >> $R/logs/grid.log 2>&1 \
    || { log "그리드 실패 $m"; exit 1; }
done
log "그리드 $(ls $R/grids/by_model/*.png | wc -l)장 — 메일"
jpegs x $R/grids/mail $R/grids/by_model/grid5_simswap__img00000025_vm.png $R/grids/by_model/grid5_diffface__img00000025_vm.png \
  $R/grids/by_model/grid5_uniface__img00000025_vm.png $R/grids/by_model/grid5_qwen2511__img00000025_vm.png $R/grids/by_model/grid5_klein9b__img00000025_vm.png
cat $C10/n20/summary/summary.md $C10/n20/qwen/table1_quality.md $C10/n20/qwen/table3_ism_cidr.md $C10/n20/flux/table1_quality.md $C10/n20/flux/table3_ism_cidr.md > $R/logs/mail_body.txt
PYTHONNOUSERSITE=1 $MPY $E/tools/notify_mail_attach.py "[exp256] 3요인 8칸 본실험 N=20 (VAE × 마스크 × 신원 인코더) × 10모델 — FaceShield ε12 대비" $R/logs/mail_body.txt \
  $C10/n20/summary/summary_cells.png $C10/n20/summary/summary_factors.png $C10/n20/qwen/table3_ism_cidr.png $C10/n20/flux/table3_ism_cidr.png \
  $C10/n20/qwen/table1_quality.png $C10/n20/flux/table1_quality.png $R/grids/mail/*.jpg >> $R/logs/mail.log 2>&1
log "=== 후속 체인 종료 ==="
