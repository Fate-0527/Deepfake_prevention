# -*- coding: utf-8 -*-
"""VGGFace2-HQ 200인물 샘플링 (det_thresh=0.05 — 합성 파이프라인들과 동일 기준).

필터: 최대 얼굴 비율 0.35~0.70 ∧ 2번째 얼굴 면적 < 최대 얼굴의 30% (다인물 배제)
det_thresh=0.5 에서는 VGGFace2-HQ 검출률이 0% 였음(GFPGAN 복원 + 타이트 크롭).
"""
import os, glob, random, csv, cv2
from insightface.app import FaceAnalysis

SEED = 20260817
OUT = '/data2/deepfake/main_exp/meta'
os.makedirs(OUT, exist_ok=True)

app = FaceAnalysis(name='antelopev2',
                   root='/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap',
                   providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))
app.det_model.det_thresh = 0.05


def area(b):
    return (b[2] - b[0]) * (b[3] - b[1])


def ok(p):
    im = cv2.imread(p)
    if im is None:
        return False
    H, W = im.shape[:2]
    f = app.get(im)
    if not f:
        return False
    f = sorted(f, key=lambda x: area(x['bbox']))
    big = f[-1]['bbox']
    if len(f) > 1 and area(f[-2]['bbox']) > 0.30 * area(big):
        return False
    return 0.35 <= (big[2] - big[0]) / W <= 0.70


random.seed(SEED)
R = '/data2/FaceDataset/VGGFace2-HQ/images/VGGface2_None_norm_512_true_bygfpgan'
ids = sorted(glob.glob(R + '/n*'))
random.shuffle(ids)

got, checked = [], 0
for d in ids:
    checked += 1
    for p in sorted(glob.glob(d + '/*.jpg'))[:5]:
        if ok(p):
            got.append(p)
            break
    if len(got) == 200:
        break
    if checked % 50 == 0:
        print(f'  인물 {checked}, 통과 {len(got)}/200', flush=True)

print(f'  최종 {len(got)}/200 (인물 {checked}명 검사)', flush=True)

npair = len(got) // 2
with open(f'{OUT}/pairs_vggface2hq.csv', 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['pair_id', 'source', 'target'])
    for i, (s, t) in enumerate(zip(got[:npair], got[npair:2 * npair])):
        w.writerow([f'p{i:03d}', s, t])
print(f'  -> {OUT}/pairs_vggface2hq.csv ({npair}쌍)', flush=True)
