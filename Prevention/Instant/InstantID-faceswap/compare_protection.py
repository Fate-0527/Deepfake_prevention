"""
End-to-end check: does the CW protective perturbation actually degrade the InstantID
face-swap output? Runs the real pipeline twice (clean source emb vs protected source emb)
on the same target, saves outputs side by side, and measures how much the swapped face
still resembles the source identity (ISM).
"""
import math, sys
sys.path.insert(0, '.')
import cv2, numpy as np, torch
from PIL import Image
from diffusers.utils import load_image
from diffusers.models import ControlNetModel
from diffusers import LCMScheduler
from insightface.app import FaceAnalysis

from pipeline_stable_diffusion_xl_instantid import draw_kps
from pipeline_stable_diffusion_xl_instantid_inpaint import StableDiffusionXLInstantIDInpaintPipeline
from faceswap import resize_img, prepareMaskAndPoseAndControlImage
from differentiable_arcface import DifferentiableArcFace
from cw_optimizer import CWProtector, CWConfig

SRC = 'examples/kaifu_resize.png'
TGT = 'examples/musk_resize.jpeg'
device = 'cuda'

app = FaceAnalysis(name='antelopev2', root='./', providers=['CUDAExecutionProvider','CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640,640))

def biggest(faces):
    return sorted(faces, key=lambda x:(x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]

def emb_of(rgb_img):
    f = biggest(app.get(cv2.cvtColor(np.array(rgb_img), cv2.COLOR_RGB2BGR)))
    return f['embedding'], f['kps']

def cos(a, b):
    return float(np.dot(a, b)/(np.linalg.norm(a)*np.linalg.norm(b)))

# ---- 1) clean source ----
src_img = resize_img(load_image(SRC))
clean_emb, src_kps = emb_of(src_img)

# ---- 2) protected source via CW ----
arc = DifferentiableArcFace('./models/antelopev2/glintr100.onnx', device)
x01 = torch.tensor(np.array(src_img).astype('float32').transpose(2,0,1)[None]/255.0, device=device)
prot = CWProtector(arc, CWConfig(epsilon=16/255, steps=300, bsearch_steps=3))
x_adv, info = prot.protect(x01, src_kps)
adv_np = (x_adv[0].permute(1,2,0).clamp(0,1).cpu().numpy()*255).astype('uint8')
Image.fromarray(adv_np).save('output/source_protected.png')
adv_emb, _ = emb_of(Image.fromarray(adv_np))
print(f'[source] ISM(adv vs clean) = {cos(adv_emb, clean_emb):.4f}  Linf={info["linf"]*255:.1f}/255')

# ---- 3) build pipeline (mirrors faceswap.py) ----
controlnet = ControlNetModel.from_pretrained('./checkpoints/ControlNetModel', torch_dtype=torch.float16)
pipe = StableDiffusionXLInstantIDInpaintPipeline.from_pretrained(
    'stabilityai/stable-diffusion-xl-base-1.0', controlnet=controlnet, torch_dtype=torch.float16)
pipe.cuda()
pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
pipe.load_ip_adapter_instantid('./checkpoints/ip-adapter.bin')
pipe.load_lora_weights('./checkpoints/pytorch_lora_weights.safetensors')
pipe.fuse_lora()

pose_image = load_image(TGT)
tgt_info = biggest(app.get(cv2.cvtColor(np.array(pose_image), cv2.COLOR_RGB2BGR)))
images, position = prepareMaskAndPoseAndControlImage(pose_image, tgt_info, 60, 40, True)
mask, pose_pre, control_image = images

neg = '(lowres, low quality, worst quality:1.2), (text:1.2), watermark, painting, drawing, illustration, glitch, deformed, mutated, cross-eyed, ugly, disfigured'
steps, mask_strength = 3, 0.7

def run(face_emb, tag):
    out = pipe(
        prompt='', negative_prompt=neg, image_embeds=face_emb,
        control_image=control_image, image=pose_pre, mask_image=mask,
        controlnet_conditioning_scale=0.8, strength=mask_strength,
        ip_adapter_scale=0.3, num_inference_steps=int(math.ceil(steps/mask_strength)),
        guidance_scale=0.0).images[0]
    x, y, w, h = position
    res = pose_image.copy()
    res.paste(out.resize((w, h)), (x, y))
    res.save(f'output/swap_{tag}.png')
    # measure: does the swapped face still look like the source?
    try:
        se = emb_of(res)[0]
        print(f'[swap-{tag}] ISM(output face vs SOURCE original) = {cos(se, clean_emb):.4f}')
    except Exception as e:
        print(f'[swap-{tag}] no face detected in output (FDFR) : {e}')

run(np.concatenate([clean_emb]), 'clean')
run(np.concatenate([adv_emb]),   'protected')
print('saved: output/swap_clean.png, output/swap_protected.png, output/source_protected.png')
