# -*- coding: utf-8 -*-
"""MTCNN 이 정렬 256 크롭에서 얼굴을 못 찾은 항목만 SCRFD 5점으로 채운다.
DiffSwap 의 검출 단계만 보강하는 것이며 정렬 수식·스왑 네트워크는 건드리지 않는다.
사용: <insightface 있는 python> fill_mtcnn_scrfd.py data/portrait/mtcnn/mtcnn_256.json data/portrait/align
"""
import sys, json, os, cv2, numpy as np
from insightface.app import FaceAnalysis
JS, ALIGN = sys.argv[1], sys.argv[2]
IR = "/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap"
app = FaceAnalysis(name="antelopev2", root=IR, providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(640, 640)); app.det_model.det_thresh = 0.05
KEYS = ['left_eye', 'right_eye', 'nose', 'mouth_left', 'mouth_right']
d = json.load(open(JS)); filled = []
for t in ('source', 'target'):
    for img, v in d.get(t, {}).items():
        if v: continue
        p = os.path.join(ALIGN, t, img)
        im = cv2.imread(p)
        if im is None: continue
        best, bs = None, -1
        for ds in (256, 512, 640):
            app.det_model.input_size = (ds, ds)
            f = app.get(im)
            if not f: continue
            g = sorted(f, key=lambda x: (x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]
            if float(g['det_score']) > bs: best, bs = g, float(g['det_score'])
        if best is None:
            print('SCRFD 도 실패', t, img, flush=True); continue
        kps = best['kps']; x0, y0, x1, y1 = [float(z) for z in best['bbox']]
        d[t][img] = [{'box': [x0, y0, x1-x0, y1-y0], 'confidence': bs,
                      'keypoints': {k: [float(kps[i][0]), float(kps[i][1])] for i, k in enumerate(KEYS)}}]
        filled.append(f'{t}/{img}')
json.dump(d, open(JS, 'w'))
print('SCRFD 로 채움:', len(filled), filled, flush=True)
