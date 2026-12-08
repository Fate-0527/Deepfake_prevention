#!/bin/bash
set -u
# G4 에서 모듈 1개씩만 빼는 단일변수 절제
#   G3a = irse2_g360      : w600k_r50 제거  -> 3항 / 가중치 2개
#   G3b = irse_g360_r50   : IRSE 2번째 전처리 제거 -> 3항 / 가중치 3개
R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners; cd $R
BW="timeout 120 ssh -o ConnectTimeout=20 -p 2222 deepfake@BLACKWELL_HOST"
CS='~/Proactive_Defense/qwen_edit_attack/celeba_study'
PY='~/Proactive_Defense/envs/protect_image/bin/python'

attack () { # $1=태그 $2=ID_MODE
  $BW "cd $CS && rm -rf /tmp/abl/$1 && mkdir -p /tmp/abl && setsid nohup env CUDA_VISIBLE_DEVICES=0 \
    STEPS=200 BSEARCH=3 LAM_VAE=1.0 LAM_ARC=1.0 LAM_NET=0 ID_MODE=$2 MERGE=max \
    IRSE_CKPT=/tmp/irse101.tar R50_ONNX=/tmp/arcface_w600k_r50.onnx TAU_VAE=0.10 TAU_ARC=-0.50 \
    EOT_K=4 EOT_MIN=0.25 SRC_DIR=/tmp/idonly20/src MASK_DIR=\$PWD/masks_celebahq OUT_DIR=/tmp/abl/$1 \
    $PY attack_ensemble.py > /tmp/abl/$1.log 2>&1 < /dev/null & echo ok" >/dev/null 2>&1
  while true; do
    n=$($BW "ls /tmp/abl/$1/*.json 2>/dev/null|wc -l" 2>/dev/null)
    [ "${n:-0}" -ge 20 ] && break
    if ! $BW "pgrep -f 'ID_MODE=$2' >/dev/null" 2>/dev/null; then
      sleep 30; n=$($BW "ls /tmp/abl/$1/*.json 2>/dev/null|wc -l" 2>/dev/null)
      [ "${n:-0}" -ge 20 ] && break
      python3 notify.py "[DeepFake] $1 공격 중단" "json ${n:-0}/20. 로그: $($BW "tail -5 /tmp/abl/$1.log" 2>/dev/null)"; return 1
    fi
    sleep 300
  done
  mkdir -p /data2/deepfake/abl/$1
  rsync -a -e "ssh -p 2222" deepfake@BLACKWELL_HOST:"/tmp/abl/$1/*" /data2/deepfake/abl/$1/ 2>/dev/null
  echo "$1 보호본 $(ls /data2/deepfake/abl/$1/*.png 2>/dev/null|wc -l)"
}

swaps () { # $1=태그
  local T=$1 S=/tmp/abl_$1 O=/data2/deepfake/tauswap
  rm -rf $S; mkdir -p $S
  while read i; do cp /data2/deepfake/abl/$T/$i.png $S/ 2>/dev/null; done < /tmp/common17.txt
  python3 - "$S" "$T" <<'PY'
import csv,sys,os
s,t=sys.argv[1],sys.argv[2]
ids=[l.strip() for l in open('/tmp/common17.txt') if l.strip()]
with open(f'/tmp/abl_{t}.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['pair_id','source','target'])
    for i in ids:
        if os.path.exists(f'{s}/{i}.png'):
            w.writerow([i,f'{s}/{i}.png','/data2/deepfake/target_candidates/m1.5.png'])
PY
  export CUDA_VISIBLE_DEVICES=1
  PAIRS_CSV=/tmp/abl_$T.csv OUT=$O/simswap_$T   ~/miniforge3/envs/simswap/bin/python swap_simswap_pair.py   >>/tmp/abl.log 2>&1
  PAIRS_CSV=/tmp/abl_$T.csv OUT=$O/inswapper_$T ~/miniforge3/envs/instantid/bin/python swap_inswapper_pair.py >>/tmp/abl.log 2>&1
  PAIRS_CSV=/tmp/abl_$T.csv OUT=$O/ipadapter_$T ~/miniforge3/envs/ip-adapter/bin/python swap_ipadapter_pair.py >>/tmp/abl.log 2>&1
  PAIRS_CSV=/tmp/abl_$T.csv OUT=$O/uniface_$T   ~/miniforge3/envs/facefusion/bin/python swap_uniface_pair.py  >>/tmp/abl.log 2>&1
  ( cd /data2/deepfake/DeepFake_Prevention/Prevention/Face-Adapter && rm -rf /tmp/fa_o_$T && \
    timeout 2400 ~/miniforge3/envs/ip-adapter/bin/python infer.py -s $S -t /tmp/fa_tgt -o /tmp/fa_o_$T >/tmp/fa_$T.log 2>&1
    D=$O/faceadapter_$T; rm -rf $D; mkdir -p $D; cp /tmp/fa_o_$T/swap/*.png $D/ 2>/dev/null )
  echo "$T: ss=$(ls $O/simswap_$T/*.png 2>/dev/null|wc -l) ins=$(ls $O/inswapper_$T/*.png 2>/dev/null|wc -l) ipa=$(ls $O/ipadapter_$T/*.png 2>/dev/null|wc -l) uni=$(ls $O/uniface_$T/*.png 2>/dev/null|wc -l) fa=$(ls $O/faceadapter_$T/*.png 2>/dev/null|wc -l)"
}

python3 notify.py "[DeepFake] 절제실험 G3a/G3b 시작" "G4에서 모듈 1개씩 제거해 최소 구성을 찾습니다."
attack G3a irse2_g360     && swaps G3a
attack G3b irse_g360_r50  && swaps G3b
python3 notify.py "[DeepFake] 절제실험 완료" "G3a(w600k 제거) / G3b(IRSE 2전처리 제거) 스왑까지 완료. 최소 손실항 판정 가능."
echo G3_ABLATION_DONE
