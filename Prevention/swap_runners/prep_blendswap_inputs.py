# -*- coding: utf-8 -*-
"""BlendSwap 입력 전처리.
README 규격: source = InsightFace norm_crop 112 / target = FFHQ 정렬 256.
"""
import os, glob, cv2, numpy as np, dlib, PIL.Image, scipy.ndimage
from insightface.app import FaceAnalysis
from insightface.utils import face_align

ROOT = '/data2/deepfake/DeepFake_Prevention/Prevention'
SRC  = f'{ROOT}/qwen_edit_attack/celeba_study/sources_celebahq'
OUTS = '/data2/deepfake/blendswap_inputs/source112'
TGT  = f'{ROOT}/qwen_edit_attack/data/target.jpg'
OUTT = f'{ROOT}/qwen_edit_attack/data/target_ffhq256.png'
PRED = f'{ROOT}/no_prompt_image_edit/DiffSwap/checkpoints/shape_predictor_68_face_landmarks.dat'

# --- 1) source: InsightFace norm_crop 112 ---
app = FaceAnalysis(name='antelopev2', root=f'{ROOT}/InstantID-faceswap', providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640)); app.det_model.det_thresh = 0.05
os.makedirs(OUTS, exist_ok=True)
n = 0; miss = []
for p in sorted(glob.glob(f'{SRC}/*.png')):
    sid = os.path.basename(p)[:-4]
    o = f'{OUTS}/{sid}.png'
    if os.path.exists(o): n += 1; continue
    img = cv2.imread(p); f = app.get(img)
    if not f: miss.append(sid); continue
    f = sorted(f, key=lambda x: (x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]
    cv2.imwrite(o, face_align.norm_crop(img, landmark=f['kps'], image_size=112)); n += 1
print(f'source112: {n}장  미검출 {len(miss)}건 {miss[:5]}', flush=True)

# --- 2) target: FFHQ 정렬 256 (공식 FFHQ recipe) ---
def ffhq_align(path, out, size=256):
    det = dlib.get_frontal_face_detector(); sp = dlib.shape_predictor(PRED)
    img_cv = cv2.imread(path); gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    faces = det(gray, 1)
    assert len(faces) > 0, 'no face for FFHQ align'
    fa = max(faces, key=lambda r: r.width()*r.height())
    lm = np.array([[p.x, p.y] for p in sp(gray, fa).parts()], dtype=np.float32)
    le, re = np.mean(lm[36:42], axis=0), np.mean(lm[42:48], axis=0)
    ec = (le+re)/2; eye_to_eye = re-le
    ml, mr = lm[48], lm[54]; mc = (ml+mr)/2
    eye_to_mouth = mc - ec
    x = eye_to_eye - np.flipud(eye_to_mouth)*[-1, 1]
    x /= np.hypot(*x); x *= max(np.hypot(*eye_to_eye)*2.0, np.hypot(*eye_to_mouth)*1.8)
    y = np.flipud(x)*[-1, 1]
    c = ec + eye_to_mouth*0.1
    quad = np.stack([c-x-y, c-x+y, c+x+y, c+x-y])
    qsize = np.hypot(*x)*2
    im = PIL.Image.open(path).convert('RGB')
    im = im.transform((size, size), PIL.Image.QUAD, (quad+0.5).flatten(), PIL.Image.BILINEAR)
    im.save(out); return qsize

q = ffhq_align(TGT, OUTT)
print(f'target FFHQ 정렬 -> {OUTT}  (qsize {q:.0f})', flush=True)
