# -*- coding: utf-8 -*-
"""전 합성모델 clean 스왑의 신원충실도(ISM_clean) 집계.
통일 타겟(data/target.jpg), CelebA-HQ 200 소스. 유효표본(ISM>=0.30) 비율까지 산출.
"""
import numpy as np, cv2, glob, os, json
from insightface.app import FaceAnalysis
app = FaceAnalysis(name='antelopev2',
                   root='/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap',
                   providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640)); app.det_model.det_thresh = 0.05
def emb(p):
    im = cv2.imread(p)
    if im is None: return None
    f = app.get(im)
    return None if not f else sorted(f, key=lambda x: (x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]['embedding']
def cos(a, b): return None if a is None or b is None else float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))

SRC = '/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/celeba_study/sources_celebahq'
CS  = '/data2/deepfake/clean_swaps'
ids = [os.path.basename(p)[:-4] for p in sorted(glob.glob(f'{SRC}/*.png'))]
refs = {i: emb(f'{SRC}/{i}.png') for i in ids}
print(f'refs {sum(v is not None for v in refs.values())}/{len(ids)}', flush=True)

out = {}
for m in sorted(os.listdir(CS)):
    d = f'{CS}/{m}'
    if not os.path.isdir(d): continue
    per, nodet = {}, 0
    for i in ids:
        p = f'{d}/{i}.png'
        if not os.path.exists(p): continue
        c = cos(refs[i], emb(p))
        if c is None: nodet += 1
        else: per[i] = c
    if not per: continue
    v = np.array(list(per.values()))
    out[m] = {'ism_mean': float(v.mean()), 'ism_std': float(v.std()), 'n': len(v),
              'nodet': nodet, 'eff_rate': float((v >= 0.30).mean()), 'per_image': per}
    print(f"{m:12s} n={len(v):3d} 미검출={nodet:2d}  ISM {v.mean():.3f} ± {v.std():.3f}  "
          f"유효(>=0.30) {100*(v>=0.30).mean():5.1f}%", flush=True)
json.dump(out, open(f'{CS}/clean_ism.json', 'w'), indent=1)
print('-> /data2/deepfake/clean_swaps/clean_ism.json')
