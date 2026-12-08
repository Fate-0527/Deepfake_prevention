#!/bin/bash
# swap_dfface_pair.sh <PAIRS_CSV> <보호소스디렉터리> <출력디렉터리> <GPU>
# DiffFace 페어 러너. image_editor.py 는 data/src 와 data/targ 를 정렬 순서로 lockstep 페어링하므로
# 같은 파일명으로 소스 i / 타겟 i 를 넣으면 그대로 1:1 페어가 된다. 출력은 output/{step}_3.png.
set -u
CSV=$1; SRC=$2; OUT=$3; G=$4
DF=/data2/deepfake/DeepFake_Prevention/Prevention/no_prompt_image_edit/DiffFace
TAG=$(basename $OUT)
W=/tmp/dfio_pair_$TAG; rm -rf $W; mkdir -p $W/data/src $W/data/targ $W/output
for f in main.py optimization models utils checkpoints; do ln -sfn $DF/$f $W/$f; done

# CSV(pair_id,source,target) 를 읽어 보호소스와 페어타겟을 같은 이름으로 배치
/usr/bin/python3 - "$CSV" "$SRC" "$W" <<'PY'
import sys, csv, os, shutil
from PIL import Image
csv_path, srcdir, w = sys.argv[1:4]
n=0
for r in csv.DictReader(open(csv_path)):
    pid=r['pair_id']; sp=f'{srcdir}/{pid}.png'
    if not os.path.exists(sp): print('  소스없음', pid); continue
    shutil.copy(sp, f'{w}/data/src/{pid}.png')
    # 타겟은 .jpeg 이므로 실제 PNG 로 변환해 둔다(확장자만 바꾸면 혼동을 부른다)
    Image.open(r['target']).convert('RGB').save(f'{w}/data/targ/{pid}.png')
    n+=1
print(f'  페어 배치 {n}장')
PY

cd $W && CUDA_VISIBLE_DEVICES=$G ~/miniforge3/envs/DiffFace/bin/python main.py --gpu_id 0 >> /tmp/dfface_pair_$TAG.log 2>&1
mkdir -p $OUT
/usr/bin/python3 - "$W" "$OUT" <<'PY'
import sys, glob, os, shutil
w,out=sys.argv[1:3]
ids=[os.path.basename(p)[:-4] for p in sorted(glob.glob(f'{w}/data/src/*.png'))]
for step,pid in enumerate(ids):
    p=f'{w}/output/{step}_3.png'
    if os.path.exists(p): shutil.copy(p, f'{out}/{pid}.png')
PY
echo "diffface_pair $TAG = $(ls $OUT/*.png 2>/dev/null|wc -l)"
