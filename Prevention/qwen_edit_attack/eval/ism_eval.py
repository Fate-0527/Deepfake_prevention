import os as _os; _os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # workspace root
# -*- coding: utf-8 -*-
"""
Objective identity check: ArcFace ISM (cosine of face embeddings) between the SOURCE identity
and the face in each headswap output. Lower ISM(vs source) = better protection.
Also reports ISM(vs target) to see if the face reverted to the target person.
"""
import cv2, numpy as np
from insightface.app import FaceAnalysis

app = FaceAnalysis(name="antelopev2", root="/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap",
                   providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640, 640))

def emb(path):
    img = cv2.imread(path)
    faces = app.get(img)
    if not faces:
        return None
    f = sorted(faces, key=lambda x:(x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]
    return f['embedding']

def cos(a, b):
    return float(np.dot(a, b)/(np.linalg.norm(a)*np.linalg.norm(b)))

src = emb("data/source.webp")
tgt = emb("data/target.jpg")

cases = {
    "clean swap (보호X)":        "results/result_clean.png",
    "null-edit CW (실패)":       "results/result_protected.png",
    "VAE 직접 CW (성공?)":       "results/result_protected_vae.png",
}
print(f"{'case':<26} {'ISM vs SOURCE':>14} {'ISM vs TARGET':>14}")
print("-"*56)
for name, path in cases.items():
    e = emb(path)
    if e is None:
        print(f"{name:<26} {'no face (FDFR!)':>14}"); continue
    print(f"{name:<26} {cos(e,src):>14.4f} {cos(e,tgt):>14.4f}")
print("\n해석: ISM vs SOURCE 가 낮을수록 보호 성공 (합성 얼굴이 소스 신원과 멀어짐).")
print("      clean 대비 얼마나 떨어졌는지가 핵심.")
