# -*- coding: utf-8 -*-
# [복사본] 원본 swap_runners/swap_instantid_pair.py (check_pins 고정 파일, 수정 금지) 대비 변경 2가지:
#   1) 생성 시드 고정 — 원본은 generator 가 없어 비결정적(메모리 exp13-14 무효 셀 원인). IID_SEED(기본 0).
#   2) FaceAnalysis allowed_modules=['detection','recognition'] — 쓰는 값은 embedding·kps·bbox 뿐이라 입력 동일, CPU 시간만 준다.
#   3) [fast] 인식은 가장 큰 얼굴 하나에만(get_biggest). 선택 규칙·계산 동일 → 임베딩·kps 동일.
# 실행 조건: cwd = Instant/InstantID-faceswap (./checkpoints, ./models 상대경로), env = /data2/cache/pipeline/envs/instantid_official
"""InstantID 페어 러너 — 타겟(pose)이 페어마다 달라지므로 마스크/포즈를 루프 안에서 준비.
env: PAIRS_CSV, OUT, [SRC_OVERRIDE_DIR]
"""
import sys, os, math, cv2, numpy as np, torch
from PIL import Image
sys.path.insert(0, '/data2/deepfake/DeepFake_Prevention/Prevention/swap_runners')
from pairs_util import load_pairs, out_path
PAIRS = load_pairs()
SEED = int(os.environ.get('IID_SEED', '0'))   # 모든 조건·모든 쌍에 같은 시드
sys.path.insert(0, '/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap')
from diffusers.utils import load_image
from diffusers.models import ControlNetModel
from diffusers import LCMScheduler
from insightface.app import FaceAnalysis
from pipeline_stable_diffusion_xl_instantid_inpaint import StableDiffusionXLInstantIDInpaintPipeline
from faceswap import resize_img, prepareMaskAndPoseAndControlImage

app = FaceAnalysis(name='antelopev2', root='./', providers=['CPUExecutionProvider'],
                   allowed_modules=['detection', 'recognition'])
app.prepare(ctx_id=0, det_size=(640, 640))
try: app.det_model.det_thresh = 0.02
except Exception: pass

def biggest(fi):
    return sorted(fi, key=lambda x: (x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]

from insightface.app.common import Face
def get_biggest(img, with_emb):
    """FaceAnalysis.get 후 biggest() 와 같은 얼굴을 고르되, 인식은 그 얼굴 하나에만 돌린다.
    원본은 det_thresh 0.02 의 오검출 얼굴 전부에 인식(glintr100)을 CPU 로 돌려 쌍당 ~17초를 썼다."""
    bboxes, kpss = app.det_model.detect(img, max_num=0, metric='default')
    if bboxes.shape[0] == 0: return None
    faces = [Face(bbox=bboxes[i, 0:4], kps=(kpss[i] if kpss is not None else None), det_score=bboxes[i, 4])
             for i in range(bboxes.shape[0])]
    f = biggest(faces)
    if with_emb: app.models['recognition'].get(img, f)
    return f

def face_emb_of(path):
    f = get_biggest(cv2.cvtColor(np.array(resize_img(load_image(path))), cv2.COLOR_RGB2BGR), True)
    return None if f is None else f['embedding']

controlnet = ControlNetModel.from_pretrained('./checkpoints/ControlNetModel', torch_dtype=torch.float16, use_safetensors=True)
pipe = StableDiffusionXLInstantIDInpaintPipeline.from_pretrained('stabilityai/stable-diffusion-xl-base-1.0', controlnet=controlnet, torch_dtype=torch.float16)
pipe.cuda(); pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
pipe.load_ip_adapter_instantid('./checkpoints/ip-adapter.bin')
pipe.load_lora_weights('./checkpoints/pytorch_lora_weights.safetensors'); pipe.fuse_lora()
NEG = '(lowres, low quality, worst quality:1.2), (text:1.2), watermark, deformed, ugly, disfigured'

n = 0
for pid, src, tgt in PAIRS:
    outp = out_path(pid)
    if os.path.exists(outp): continue
    try:
        emb = face_emb_of(src)
        if emb is None: print('NODET_SRC', pid, flush=True); continue
        pose_image = load_image(tgt)
        pf = get_biggest(cv2.cvtColor(np.array(pose_image), cv2.COLOR_RGB2BGR), False)   # kps·bbox 만 쓴다
        if pf is None: print('NODET_TGT', pid, flush=True); continue
        images, position = prepareMaskAndPoseAndControlImage(pose_image, pf, 60, 40, True)
        mask, pose_pp, control_image = images
        img = pipe(prompt='', negative_prompt=NEG, image_embeds=emb, control_image=control_image,
                   image=pose_pp, mask_image=mask, controlnet_conditioning_scale=0.8, strength=0.7,
                   ip_adapter_scale=0.3, num_inference_steps=int(math.ceil(3/0.7)), guidance_scale=0.0,
                   generator=torch.Generator(device='cuda').manual_seed(SEED)).images[0]
        x, y, w, h = position; img = img.resize((w, h))
        pose2 = pose_image.copy(); pose2.paste(img, (x, y)); pose2.save(outp); n += 1
    except Exception as e:
        print('FAIL', pid, repr(e)[:120], flush=True)
print(f'IID_PAIR_DONE {n}', flush=True)
