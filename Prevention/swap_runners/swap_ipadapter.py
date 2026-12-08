# -*- coding: utf-8 -*-
"""IP-Adapter FaceID face-swap 러너 (표준 SD1.5 + FaceID LoRA + img2img + 얼굴 마스크 합성).
인페인팅 UNet은 FaceID LoRA(표준 UNet용)와 비호환이라 표준 파이프라인을 쓰고,
img2img로 타겟 구도를 유지한 뒤 얼굴 타원 밖은 원본 타겟으로 되돌려 합성한다.
env: SRC_DIR, OUT, TARGET, STRENGTH(기본 0.75), SCALE(IP scale, 기본 1.0)
"""
import os, sys, glob, time, cv2, numpy as np, torch
from PIL import Image
IPA = '/data2/deepfake/DeepFake_Prevention/Prevention/Instant/IP-Adapter'
sys.path.insert(0, IPA)
from diffusers import StableDiffusionImg2ImgPipeline, DDIMScheduler
from insightface.app import FaceAnalysis
from ip_adapter.ip_adapter_faceid import IPAdapterFaceID

SRC_DIR, OUT, TARGET = os.environ['SRC_DIR'], os.environ['OUT'], os.environ['TARGET']
STEPS = int(os.environ.get('STEPS', '30')); STRENGTH = float(os.environ.get('STRENGTH', '0.75'))
SCALE = float(os.environ.get('SCALE', '1.0'))
os.makedirs(OUT, exist_ok=True); dev = 'cuda'

app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640)); app.det_model.det_thresh = 0.05

pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    'runwayml/stable-diffusion-v1-5', torch_dtype=torch.float16, safety_checker=None)
pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
pipe.to(dev); pipe.set_progress_bar_config(disable=True)
LORA = f'{IPA}/checkpoints/ip-adapter-faceid_sd15_lora.safetensors'
pipe.load_lora_weights(LORA); pipe.fuse_lora()
ip = IPAdapterFaceID(pipe, f'{IPA}/checkpoints/ip-adapter-faceid_sd15.bin', dev)

tgt = cv2.resize(cv2.imread(TARGET), (512, 512), interpolation=cv2.INTER_AREA)
f = sorted(app.get(tgt), key=lambda x: (x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]
x0, y0, x1, y1 = [int(v) for v in f['bbox']]
cx, cy = (x0+x1)//2, (y0+y1)//2
m = np.zeros((512, 512), np.float32)
cv2.ellipse(m, (cx, cy), (int((x1-x0)*0.60), int((y1-y0)*0.66)), 0, 0, 360, 1.0, -1)
m = cv2.GaussianBlur(m, (61, 61), 0)[..., None]          # 부드러운 경계
tgt_rgb = cv2.cvtColor(tgt, cv2.COLOR_BGR2RGB)
tgt_pil = Image.fromarray(tgt_rgb)
print(f'[ipadapter] bbox=({x0},{y0},{x1},{y1}) 마스크 {100*(m>0.5).mean():.1f}% strength={STRENGTH}', flush=True)

PROMPT = 'a photo of a person, best quality, high quality, sharp details'
NEG = 'monochrome, lowres, bad anatomy, worst quality, low quality, blurry, cartoon, painting'
t0 = time.time(); n = 0; nodet = 0
for p in sorted(glob.glob(SRC_DIR + '/*.png')):
    sid = os.path.splitext(os.path.basename(p))[0]; outp = f'{OUT}/{sid}.png'
    if os.path.exists(outp): continue
    fs = app.get(cv2.imread(p))
    if not fs: print('NODET', sid, flush=True); nodet += 1; continue
    fs = sorted(fs, key=lambda x: (x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]
    fe = torch.from_numpy(fs.normed_embedding).unsqueeze(0)
    gen = ip.generate(faceid_embeds=fe, prompt=PROMPT, negative_prompt=NEG, num_samples=1,
                      scale=SCALE, num_inference_steps=STEPS, seed=0,
                      image=tgt_pil, strength=STRENGTH)[0]
    g = np.asarray(gen.convert('RGB').resize((512, 512)), np.float32)
    out = (g * m + tgt_rgb.astype(np.float32) * (1 - m)).clip(0, 255).astype(np.uint8)
    Image.fromarray(out).save(outp); n += 1
print(f'IPADAPTER_BATCH_DONE {n}장 미검출 {nodet} 총 {time.time()-t0:.0f}s', flush=True)
