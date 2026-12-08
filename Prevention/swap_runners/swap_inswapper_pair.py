# -*- coding: utf-8 -*-
"""inswapper_128 페어 러너 (InsightFace). 소스 임베딩은 buffalo_l w600k_r50.
env: PAIRS_CSV, OUT, [SRC_OVERRIDE_DIR]
"""
import sys, os, cv2, numpy as np, onnxruntime as ort
sys.path.insert(0,'/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners')
from pairs_util import load_pairs, out_path
from insightface.app import FaceAnalysis
from insightface.utils import face_align

MODEL='/data2/deepfake/models_inswapper.onnx'
sess=ort.InferenceSession(MODEL, providers=['CUDAExecutionProvider','CPUExecutionProvider'])
print('[inswapper] providers=', sess.get_providers(), flush=True)
# emap: inswapper 는 임베딩을 emap 으로 사영해 사용
import onnx
from onnx import numpy_helper
_m=onnx.load(MODEL)
emap=numpy_helper.to_array(_m.graph.initializer[-1])
print('[inswapper] emap', emap.shape, flush=True)

app=FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640,640)); app.det_model.det_thresh=0.05
def biggest(fs): return sorted(fs,key=lambda x:(x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]

n=0; fail=[]
for pid, src, tgt in load_pairs():
    outp=out_path(pid)
    if os.path.exists(outp): continue
    try:
        s=cv2.imread(src); t=cv2.imread(tgt)
        fs=app.get(s); ft=app.get(t)
        if not fs or not ft: fail.append(pid); continue
        sf, tf = biggest(fs), biggest(ft)
        # 소스 임베딩 -> emap 사영 -> 정규화
        lat = sf['embedding'].reshape(1,-1) @ emap
        lat = lat / np.linalg.norm(lat)
        # 타겟 얼굴 128 정렬
        aimg, M = face_align.norm_crop2(t, tf['kps'], 128)
        blob = cv2.cvtColor(aimg, cv2.COLOR_BGR2RGB).astype(np.float32)/255.0
        blob = blob.transpose(2,0,1)[None]
        out = sess.run(None, {'target': blob, 'source': lat.astype(np.float32)})[0][0]
        out = (out.transpose(1,2,0)*255).clip(0,255).astype(np.uint8)
        out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
        # 역워프해 타겟에 합성 — insightface INSwapper.get() 의 블렌딩을 그대로 따른다.
        # (고정 21px 블러로 128 정사각 전체를 붙이면 사각 경계선이 남는다)
        IM = cv2.invertAffineTransform(M)
        H,W = t.shape[:2]
        warped = cv2.warpAffine(out, IM, (W,H), borderValue=0.0)
        img_white = cv2.warpAffine(np.full((128,128), 255, dtype=np.float32), IM, (W,H), borderValue=0.0)
        img_white[img_white > 20] = 255
        mh, mw = np.where(img_white == 255)
        mask_h = int(mh.max() - mh.min()); mask_w = int(mw.max() - mw.min())
        mask_size = int(np.sqrt(mask_h * mask_w))
        k = max(mask_size // 10, 10)
        img_mask = cv2.erode(img_white, np.ones((k, k), np.uint8), iterations=1)
        k = max(mask_size // 20, 5)
        img_mask = cv2.GaussianBlur(img_mask, (2*k+1, 2*k+1), 0) / 255.0
        img_mask = img_mask[..., None]
        res = (img_mask * warped.astype(np.float32) + (1 - img_mask) * t.astype(np.float32)).astype(np.uint8)
        cv2.imwrite(outp, res); n+=1
    except Exception as e:
        fail.append(pid); print('FAIL', pid, repr(e)[:90], flush=True)
print(f'INSWAPPER_PAIR_DONE {n} 실패={len(fail)}', flush=True)
