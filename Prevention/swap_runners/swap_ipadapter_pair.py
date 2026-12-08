# -*- coding: utf-8 -*-
"""IP-Adapter-FaceID 페어 러너 (img2img 기반 face swap).
타겟을 init 이미지로 두고 소스의 ArcFace(buffalo_l w600k_r50) 임베딩으로 신원을 주입한 뒤,
타겟의 얼굴 영역만 결과로 교체(블렌딩)한다.
env: PAIRS_CSV, OUT, [SRC_OVERRIDE_DIR], [STRENGTH], [SCALE]
"""
import sys, os, cv2, numpy as np, torch
from PIL import Image
RUN='/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners'
IPA='/data2/deepfake/DeepFake_Prevention/Prevention/Instant/IP-Adapter'
sys.path.insert(0, RUN); sys.path.insert(0, IPA)
from pairs_util import load_pairs, out_path
PAIRS = load_pairs()

from diffusers import StableDiffusionImg2ImgPipeline, DDIMScheduler
from ip_adapter.ip_adapter_faceid import IPAdapterFaceID
from insightface.app import FaceAnalysis

STRENGTH = float(os.environ.get('STRENGTH', '0.55'))
SCALE    = float(os.environ.get('SCALE', '1.0'))
DEV='cuda'

app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640,640)); app.det_model.det_thresh=0.05

pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    'runwayml/stable-diffusion-v1-5', torch_dtype=torch.float16, safety_checker=None)
pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
ip = IPAdapterFaceID(pipe, f'{IPA}/checkpoints/ip-adapter-faceid_sd15.bin', DEV)
print('[ipadapter] loaded faceid_sd15', flush=True)

def biggest(fs):
    return sorted(fs, key=lambda x:(x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]

def face_mask(img_bgr, f, grow=0.35):
    h,w = img_bgr.shape[:2]
    x0,y0,x1,y1 = f['bbox']
    fw,fh = x1-x0, y1-y0
    x0=max(0,int(x0-grow*fw)); x1=min(w,int(x1+grow*fw))
    y0=max(0,int(y0-grow*fh)); y1=min(h,int(y1+grow*fh))
    m=np.zeros((h,w),np.float32)
    cv2.ellipse(m, ((x0+x1)//2,(y0+y1)//2), ((x1-x0)//2,(y1-y0)//2), 0,0,360, 1.0, -1)
    return cv2.GaussianBlur(m,(61,61),0)[...,None]

n=0; fail=[]
for pid, src, tgt in PAIRS:
    outp = out_path(pid)
    if os.path.exists(outp): continue
    try:
        s_bgr = cv2.imread(src); t_bgr = cv2.imread(tgt)
        fs = app.get(s_bgr); ft = app.get(t_bgr)
        if not fs or not ft: fail.append((pid,'nodet')); continue
        emb = torch.from_numpy(biggest(fs)['embedding'] / np.linalg.norm(biggest(fs)['embedding'])).unsqueeze(0).to(DEV, torch.float16)
        tgt_pil = Image.fromarray(cv2.cvtColor(t_bgr, cv2.COLOR_BGR2RGB)).resize((512,512), Image.LANCZOS)
        img = ip.generate(faceid_embeds=emb, num_samples=1, seed=2026,
                          image=tgt_pil, strength=STRENGTH, guidance_scale=7.5,
                          num_inference_steps=30, scale=SCALE)[0]
        H,W = t_bgr.shape[:2]
        gen = cv2.cvtColor(np.array(img.resize((W,H), Image.LANCZOS)), cv2.COLOR_RGB2BGR)
        m = face_mask(t_bgr, biggest(ft))
        out = (gen.astype(np.float32)*m + t_bgr.astype(np.float32)*(1-m)).astype(np.uint8)
        cv2.imwrite(outp, out); n+=1
        if n%10==0: print('IPA', n, flush=True)
    except Exception as e:
        fail.append((pid, repr(e)[:80])); print('FAIL', pid, repr(e)[:80], flush=True)
print(f'IPADAPTER_PAIR_DONE {n} 실패={len(fail)}', flush=True)
