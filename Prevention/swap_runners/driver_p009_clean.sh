#!/bin/bash
set -u
# p009 소스 교체(검은 이미지 -> 동일 인물 정상 사진)에 따른 clean 재생성
R=/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners; cd $R
CSV=/tmp/p009.csv
O=/data2/deepfake/main_exp/clean/vggface2hq
for m in simswap diffface diffswap blendswap instantid inswapper ipadapter faceadapter; do rm -f $O/$m/p009.png; done
export CUDA_VISIBLE_DEVICES=0

PAIRS_CSV=$CSV OUT=$O/simswap   ~/miniforge3/envs/simswap/bin/python swap_simswap_pair.py     >>/tmp/p009.log 2>&1
PAIRS_CSV=$CSV OUT=$O/inswapper ~/miniforge3/envs/instantid/bin/python swap_inswapper_pair.py >>/tmp/p009.log 2>&1
PAIRS_CSV=$CSV OUT=$O/ipadapter ~/miniforge3/envs/ip-adapter/bin/python swap_ipadapter_pair.py >>/tmp/p009.log 2>&1
PAIRS_CSV=$CSV OUT=$O/instantid ~/miniforge3/envs/instantid/bin/python swap_instantid_pair.py >>/tmp/p009.log 2>&1

# BlendSwap: 전용 스테이징 필요
PAIRS_CSV=$CSV STAGE=/tmp/p009_bs ~/miniforge3/envs/blendface/bin/python prep_blendswap_pairs.py >>/tmp/p009.log 2>&1
STAGE=/tmp/p009_bs OUT=$O/blendswap ~/miniforge3/envs/blendface/bin/python swap_blendswap_pair.py >>/tmp/p009.log 2>&1

# DiffFace
DF=/data2/deepfake/DeepFake_Prevention/Prevention/no_prompt_image_edit/DiffFace
W=/tmp/p009_df; rm -rf $W; mkdir -p $W/data/src $W/data/targ $W/output
for f in main.py optimization models utils checkpoints; do ln -sfn $DF/$f $W/$f; done
python3 - <<'PY'
import csv, shutil
r=[x for x in csv.DictReader(open('/tmp/p009.csv'))][0]
shutil.copy(r['source'], '/tmp/p009_df/data/src/p009.png')
shutil.copy(r['target'], '/tmp/p009_df/data/targ/p009.png')
PY
( cd $W && CUDA_VISIBLE_DEVICES=0 ~/miniforge3/envs/DiffFace/bin/python main.py --gpu_id 0 >>/tmp/p009.log 2>&1 )
[ -f $W/output/0_3.png ] && cp $W/output/0_3.png $O/diffface/p009.png

# DiffSwap
D=/data2/deepfake/DeepFake_Prevention/Prevention/no_prompt_image_edit/DiffSwap
( cd $D && rm -rf data/portrait_jpg data/portrait && mkdir -p data/portrait_jpg/source data/portrait_jpg/target
  python3 - <<'PY'
import csv, shutil
r=[x for x in csv.DictReader(open('/tmp/p009.csv'))][0]
shutil.copy(r['source'], 'data/portrait_jpg/source/p009.png')
shutil.copy(r['target'], 'data/portrait_jpg/target/t009.png')
PY
  export PATH=$HOME/miniforge3/envs/diffswap_env/bin:$PATH
  DIFFSWAP_PAIRED=0 DIFFSWAP_GPU=0 python pipeline.py >>/tmp/p009.log 2>&1 )
for dd in $D/data/portrait/swap_res_ori/diffswap_0.01/*/; do cp "$dd"/*.png $O/diffswap/p009.png 2>/dev/null; done

echo "p009 재생성 결과:"
for m in simswap diffface diffswap blendswap instantid inswapper ipadapter; do
  echo -n "  $m: "; [ -f $O/$m/p009.png ] && echo "OK" || echo "실패"
done
python3 notify.py "[DeepFake] p009 clean 재생성 완료" "$(for m in simswap diffface diffswap blendswap instantid inswapper ipadapter; do echo -n "$m=$([ -f $O/$m/p009.png ] && echo O || echo X) "; done)"
echo P009_CLEAN_DONE
