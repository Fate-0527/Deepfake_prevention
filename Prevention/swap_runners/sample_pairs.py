# -*- coding: utf-8 -*-
"""본 실험 샘플링: CelebA-HQ 200장 / VGGFace2-HQ 200인물 -> 각 소스100/타겟100 페어
품질 필터: 얼굴 1개 검출 ∧ 0.35 <= 얼굴폭/이미지폭 <= 0.70
"""
import os, glob, random, csv, cv2
from insightface.app import FaceAnalysis

SEED = 20260817
OUT = '/data2/deepfake/main_exp/meta'
os.makedirs(OUT, exist_ok=True)
app = FaceAnalysis(name='antelopev2',
                   root='/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap',
                   providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640)); app.det_model.det_thresh = 0.5

def ok(p):
    im = cv2.imread(p)
    if im is None: return False
    H, W = im.shape[:2]
    f = app.get(im)
    if len(f) != 1: return False
    b = f[0]['bbox']
    r = (b[2]-b[0]) / W
    return 0.35 <= r <= 0.70

def collect(cands, need, label):
    """무작위 순회하며 품질 통과분만 need개 확보"""
    random.shuffle(cands)
    got, checked = [], 0
    for p in cands:
        checked += 1
        if ok(p):
            got.append(p)
            if len(got) == need: break
        if checked % 100 == 0:
            print(f'  [{label}] 검사 {checked}, 통과 {len(got)}/{need}', flush=True)
    print(f'  [{label}] 최종 통과 {len(got)}/{need} (검사 {checked}장)', flush=True)
    return got

def write(pairs, name):
    with open(f'{OUT}/{name}', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['pair_id', 'source', 'target'])
        for i, (s, t) in enumerate(pairs): w.writerow([f'p{i:03d}', s, t])
    print(f'  -> {OUT}/{name} ({len(pairs)}쌍)', flush=True)

random.seed(SEED)
print('=== CelebA-HQ ===', flush=True)
cel = collect(sorted(glob.glob('/data2/FaceDataset/CelebA_HQ/1024/*.jpeg')), 200, 'celebahq')
write(list(zip(cel[:100], cel[100:200])), 'pairs_celebahq.csv')

print('=== VGGFace2-HQ (인물당 1장) ===', flush=True)
R = '/data2/FaceDataset/VGGFace2-HQ/images/VGGface2_None_norm_512_true_bygfpgan'
ids = sorted(glob.glob(R + '/n*')); random.shuffle(ids)
vgg, checked = [], 0
for d in ids:
    checked += 1
    imgs = sorted(glob.glob(d + '/*.jpg'))
    for p in imgs[:5]:                 # 인물당 최대 5장까지 시도, 1장 확보되면 다음 인물
        if ok(p): vgg.append(p); break
    if len(vgg) == 200: break
    if checked % 50 == 0: print(f'  [vgg] 인물 {checked}, 통과 {len(vgg)}/200', flush=True)
print(f'  [vgg] 최종 {len(vgg)}/200 (인물 {checked}명 검사)', flush=True)
write(list(zip(vgg[:100], vgg[100:200])), 'pairs_vggface2hq.csv')
