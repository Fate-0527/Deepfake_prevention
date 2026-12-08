# -*- coding: utf-8 -*-
"""UniFace(facefusion uniface_256.onnx) 배치 러너.
facefusion 설정 준수: template=ffhq_512, size=256, mean/std=0.5 -> [-1,1]
소스·타겟 모두 FFHQ 정렬 크롭을 입력으로 받는다.
env: SRC_DIR(FFHQ정렬 256), OUT, TARGET(FFHQ정렬 256)
"""
import os, glob, time, cv2, numpy as np, onnxruntime as ort

MODEL = '/data2/deepfake/DeepFake_Prevention/Prevention/facefusion/.assets/models/uniface_256.onnx'
SRC_DIR, OUT, TARGET = os.environ['SRC_DIR'], os.environ['OUT'], os.environ['TARGET']
os.makedirs(OUT, exist_ok=True)
prov = ['CUDAExecutionProvider', 'CPUExecutionProvider']
sess = ort.InferenceSession(MODEL, providers=prov)
print(f'[uniface] providers={sess.get_providers()}', flush=True)

def prep(p):
    im = cv2.imread(p)
    im = cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    im = (im - 0.5) / 0.5                      # mean/std = 0.5
    return im.transpose(2, 0, 1)[None]

tgt = prep(TARGET)
t0 = time.time(); n = 0
for p in sorted(glob.glob(SRC_DIR + '/*.png')):
    sid = os.path.splitext(os.path.basename(p))[0]; outp = f'{OUT}/{sid}.png'
    if os.path.exists(outp): continue
    o = sess.run(None, {'target': tgt, 'source': prep(p)})[0][0]
    o = (o.transpose(1, 2, 0) * 0.5 + 0.5).clip(0, 1) * 255
    cv2.imwrite(outp, cv2.cvtColor(o.astype(np.uint8), cv2.COLOR_RGB2BGR)); n += 1
print(f'UNIFACE_BATCH_DONE {n}장 총 {time.time()-t0:.0f}s', flush=True)
