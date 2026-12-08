#!/bin/bash
# 1단계 스왑: DiT 4종 전부 Blackwell (방안 A)
#   조건 5개 x 데이터셋 2개, 조건당 200쌍. CelebA 를 먼저 끝낸다.
#   재실행해도 이미 생성된 파일은 건너뛴다(러너가 출력 존재 시 skip).
set -u
P=/data2/deepfake/DeepFake_Prevention/Prevention; cd $P
E=/data2/deepfake/exp256
BW="ssh -p 2222 deepfake@BLACKWELL_HOST"
PY_BW='~/Proactive_Defense/envs/protect_image/bin/python'
UP="head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving the hair, eye color, nose structure of Picture 2. copy the direction of the eye, head rotation, micro expressions from Picture 1, high quality, sharp details, 4k.  Describe the expression in Picture 1 and copy it to the new image."

srcdir () {  # 조건 -> 소스 디렉터리
  case $2 in
    clean) echo $E/src256/$1 ;;
    *)     echo $E/prot/$1/$2 ;;
  esac
}

echo "[swap] 보호본 대기 $(date)"
# [2026-09-27] 전체 대기를 없앤다: 준비된 조건부터 먼저 돌리고, 미완 조건은 마지막에 재시도
for ds in celeba vgg; do
  for c in ours8 ours12; do
    until [ "$(ls $(srcdir $ds $c)/*.png 2>/dev/null | wc -l)" -ge 200 ]; do sleep 300; done
  done
done
echo "[swap] Ours 보호본 확인, 준비된 조건부터 시작 $(date)"
bash $P/swap_runners/check_pins.sh || { echo "[swap] ABORT 지문 불일치"; exit 1; }

# 타깃 전송 (1회)
for ds in celeba vgg; do
  $BW "mkdir -p /tmp/exp256/tgt_$ds"
  rsync -a -e "ssh -p 2222" $E/tgt256/$ds/ deepfake@BLACKWELL_HOST:/tmp/exp256/tgt_$ds/
done

for ds in celeba vgg; do
 for cond in clean ours8 fs8 ours12 fs12; do
  SD=$(srcdir $ds $cond)
  n=$(ls $SD/*.png 2>/dev/null | wc -l)
  [ "$n" -ge 200 ] || { echo "[swap] $ds/$cond 소스 $n장 — 건너뜀"; continue; }

  # 소스 전송 + BW 경로 CSV 생성
  $BW "mkdir -p /tmp/exp256/s_${cond}_$ds"
  rsync -a -e "ssh -p 2222" $SD/ deepfake@BLACKWELL_HOST:/tmp/exp256/s_${cond}_$ds/
  python3 - "$E/csv/clean_$ds.csv" "$cond" "$ds" <<'PY'
import csv, os, sys
src_csv, cond, ds = sys.argv[1:4]
rows=[]
for r in csv.DictReader(open(src_csv)):
    pid=r["pair_id"]; tgt=os.path.basename(r["target"])
    rows.append([pid, f"/tmp/exp256/s_{cond}_{ds}/{pid}.png", f"/tmp/exp256/tgt_{ds}/{tgt}"])
out=f"/data2/deepfake/exp256/csv/bw_{cond}_{ds}.csv"
with open(out,"w",newline="") as f:
    w=csv.writer(f); w.writerow(["pair_id","source","target"]); w.writerows(rows)
print(f"  CSV {out}: {len(rows)}쌍")
PY
  rsync -a -e "ssh -p 2222" $E/csv/bw_${cond}_${ds}.csv deepfake@BLACKWELL_HOST:/tmp/exp256/

  for m in klein4b klein9b qwen2511 qwen2509; do
    OUTD=$E/swaps/$ds/$cond/$m
    have=$(ls $OUTD/*.png 2>/dev/null | wc -l)
    [ "$have" -ge 200 ] && { echo "[swap] $ds/$cond/$m 이미 완료"; continue; }
    t0=$(date +%s)
    case $m in
      klein4b)  CMD="KLEIN_SIZE=4b PAIRS_CSV=/tmp/exp256/bw_${cond}_${ds}.csv OUT=/tmp/exp256/sw_${cond}_${ds}/$m $PY_BW /tmp/klein_swap_pair.py";;
      klein9b)  CMD="KLEIN_SIZE=9b PAIRS_CSV=/tmp/exp256/bw_${cond}_${ds}.csv OUT=/tmp/exp256/sw_${cond}_${ds}/$m $PY_BW /tmp/klein_swap_pair.py";;
      qwen2511) CMD="QWEN_MODEL=Qwen/Qwen-Image-Edit-2511 BFS_LORA=bfs_head_v5_2511_original.safetensors BFS_PROMPT='$UP' PAIRS_CSV=/tmp/exp256/bw_${cond}_${ds}.csv OUT=/tmp/exp256/sw_${cond}_${ds}/$m $PY_BW /tmp/qwen_batch_lora_pair.py";;
      qwen2509) CMD="QWEN_MODEL=Qwen/Qwen-Image-Edit-2509 BFS_LORA=bfs_head_v4_qwen_image_edit_2509.safetensors BFS_PROMPT='$UP' PAIRS_CSV=/tmp/exp256/bw_${cond}_${ds}.csv OUT=/tmp/exp256/sw_${cond}_${ds}/$m $PY_BW /tmp/qwen_batch_lora_pair.py";;
    esac
    $BW "CUDA_VISIBLE_DEVICES=0 $CMD" >> $P/exp256_swaps.log 2>&1
    mkdir -p $OUTD
    rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:/tmp/exp256/sw_${cond}_${ds}/$m/ $OUTD/ 2>/dev/null
    echo "[swap] $ds/$cond/$m = $(ls $OUTD/*.png 2>/dev/null|wc -l)/200 ($(( $(date +%s)-t0 ))s) $(date +%m-%d\ %H:%M)"
  done
 done
 echo "[swap] === $ds 완료 $(date) ==="
done
echo "EXP256_SWAPS_DONE $(date)"
