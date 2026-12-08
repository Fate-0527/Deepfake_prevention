# -*- coding: utf-8 -*-
"""본 실험 Stage3용: CSV에 지정된 소스만 VAE 규격 리사이즈 + ArcFace 잠재 마스크 생성.

prep_all_celebahq.py 와 동일한 마스크 규약을 따르되,
 - 디렉터리 스캔 대신 PAIRS_CSV 의 source 컬럼만 처리
 - 나이/얼굴개수 필터 없음 (샘플링 단계에서 이미 적용됨)
 - pair_id 를 파일명으로 사용해 페어와 1:1 대응
 - orig_w/orig_h 를 함께 저장해 공격 후 원본 크기로 복원할 수 있게 함

env: PAIRS_CSV, OUT_SRC, OUT_MASK
"""
import os, csv, math, json, numpy as np, cv2
from PIL import Image
from skimage import transform as trans
from matplotlib.path import Path
from insightface.app import FaceAnalysis

IR = "/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap"
VAE_IMAGE_SIZE = 1048576
ARCFACE_DST = np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],
                        [41.5493,92.3655],[70.7299,92.2041]], dtype=np.float32)
CSV_P  = os.environ['PAIRS_CSV']
OUT_S  = os.environ['OUT_SRC']
OUT_M  = os.environ['OUT_MASK']
os.makedirs(OUT_S, exist_ok=True); os.makedirs(OUT_M, exist_ok=True)

app = FaceAnalysis(name="antelopev2", root=IR, providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(640,640)); app.det_model.det_thresh = 0.05

def vae_dims(r):
    A = VAE_IMAGE_SIZE
    return round(math.sqrt(A*r)/32)*32, round(math.sqrt(A/r)/32)*32

def arcface_mask(kps, Lh, Lw):
    tf = trans.SimilarityTransform(); tf.estimate(kps.astype(np.float32), ARCFACE_DST)
    Minv = np.linalg.inv(tf.params); t = np.linspace(0, 2*np.pi, 240)
    tpl = np.stack([56+52*np.cos(t), 60+60*np.sin(t)], 1).astype(np.float32)
    poly = (Minv @ np.concatenate([tpl, np.ones((len(tpl),1), np.float32)], 1).T).T[:, :2]
    gx, gy = np.meshgrid(np.arange(Lw)*8+4, np.arange(Lh)*8+4)
    m = Path(poly).contains_points(np.stack([gx.ravel(), gy.ravel()], 1)).reshape(Lh, Lw)
    return m, poly, math.degrees(math.atan2(tf.params[1,0], tf.params[0,0]))

def bbox_mask(kps, vw, vh, Lh, Lw):
    x0,y0 = kps.min(0); x1,y1 = kps.max(0); fw = x1-x0; fh = y1-y0
    bx0 = max(0, x0-0.9*fw); bx1 = min(vw, x1+0.9*fw)
    by0 = max(0, y0-1.3*fh); by1 = min(vh, y1+1.1*fh)
    m = np.zeros((Lh,Lw), bool); m[int(by0/8):int(by1/8)+1, int(bx0/8):int(bx1/8)+1] = True
    return m

rows = list(csv.DictReader(open(CSV_P)))
meta, done, skip = {}, 0, []
for r in rows:
    pid, f = r['pair_id'], r['source']
    if os.path.exists(f'{OUT_M}/{pid}.npz'): done += 1; continue
    src = Image.open(f).convert("RGB")
    ow, oh = src.size
    vw, vh = vae_dims(ow/oh); Lh, Lw = vh//8, vw//8
    im = src.resize((vw, vh), Image.LANCZOS)
    # det_size 를 여러 개 시도해 검출 점수가 가장 높은 결과를 채택한다.
    # VGGFace2-HQ(512 원본 -> 1024 확대)는 얼굴이 프레임을 꽉 채워
    # det_size=640 에서 score 0.065 / 랜드마크 50px 이상 오차가 났다. 512 에서는 0.60 대.
    bgr = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    g, gs, gds = None, -1.0, 0
    for _ds in (512, 640, 1024):
        app.det_model.input_size = (_ds, _ds)
        _d = app.get(bgr)
        if not _d: continue
        _g = sorted(_d, key=lambda x: (x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]
        if float(_g['det_score']) > gs: g, gs, gds = _g, float(_g['det_score']), _ds
    if g is None:
        skip.append(pid); continue
    kps = g['kps'].astype(np.float32)
    mB, poly, rot = arcface_mask(kps, Lh, Lw); mA = bbox_mask(kps, vw, vh, Lh, Lw)
    im.save(f'{OUT_S}/{pid}.png')
    np.savez(f'{OUT_M}/{pid}.npz', kps=kps, arcface=mB, bbox=mA, poly=poly,
             vw=vw, vh=vh, rot=rot, orig_w=ow, orig_h=oh)
    meta[pid] = dict(src=f, vw=vw, vh=vh, orig_w=ow, orig_h=oh,
                     cells_arcface=int(mB.sum()), cells_bbox=int(mA.sum()), rot=float(rot),
                     det_score=gs, det_size=gds)
    done += 1
    if done % 25 == 0: print(f'  prepped {done}/{len(rows)}', flush=True)
# 기존 meta.json 을 덮어쓰지 않고 병합한다 (일부 pid 만 재생성할 때 전체가 날아가는 사고 방지)
_mp = f'{OUT_M}/meta.json'
if os.path.exists(_mp):
    try:
        _old = json.load(open(_mp))
        if isinstance(_old, dict): _old.update(meta); meta = _old
    except Exception as e:
        print('[warn] 기존 meta.json 읽기 실패, 새로 씀:', repr(e)[:80], flush=True)
json.dump(meta, open(_mp,'w'), indent=1)
print(f'DONE prepped={done}/{len(rows)} skipped={len(skip)} {skip if skip else ""}', flush=True)
