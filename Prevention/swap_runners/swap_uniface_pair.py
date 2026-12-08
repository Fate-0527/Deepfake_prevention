# -*- coding: utf-8 -*-
"""UniFace 페어 러너. facefusion 규격: 256, mean/std=0.5.
env: PAIRS_CSV, OUT, [SRC_OVERRIDE_DIR]
"""
import os, sys, time, cv2, numpy as np, onnxruntime as ort
sys.path.insert(0, '/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners')
from pairs_util import load_pairs, out_path

MODEL = '/data2/deepfake/DeepFake_Prevention/Prevention/facefusion/.assets/models/uniface_256.onnx'
sess = ort.InferenceSession(MODEL, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
print(f'[uniface] providers={sess.get_providers()}', flush=True)

def prep(p):
    im = cv2.imread(p)
    im = cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return ((im - 0.5) / 0.5).transpose(2, 0, 1)[None]

t0 = time.time(); n = 0
for pid, src, tgt in load_pairs():
    outp = out_path(pid)
    if os.path.exists(outp): continue
    o = sess.run(None, {'target': prep(tgt), 'source': prep(src)})[0][0]
    o = (o.transpose(1, 2, 0) * 0.5 + 0.5).clip(0, 1) * 255
    cv2.imwrite(outp, cv2.cvtColor(o.astype(np.uint8), cv2.COLOR_RGB2BGR)); n += 1
print(f'UNIFACE_PAIR_DONE {n} {time.time()-t0:.0f}s', flush=True)
