import os, numpy as np, cv2, dlib, PIL.Image
ROOT = '/data2/deepfake/DeepFake_Prevention/Prevention'
TGT  = f'{ROOT}/qwen_edit_attack/data/target.jpg'
OUTT = f'{ROOT}/qwen_edit_attack/data/target_ffhq256.png'
PRED = f'{ROOT}/no_prompt_image_edit/DiffSwap/checkpoints/shape_predictor_68_face_landmarks.dat'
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
