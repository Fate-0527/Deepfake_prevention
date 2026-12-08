# -*- coding: utf-8 -*-
"""
InstantID experiment: attack the FACE-CROP ArcFace embedding (what InstantID uses) vs the
WHOLE-IMAGE ArcFace embedding (user's idea). Both optimized untargeted (push far from clean),
then run the real InstantID inpaint swap and measure output-face ISM.

Hypothesis (causal-path principle): InstantID consumes the aligned FACE-CROP embedding, so the
face-crop attack should transfer; the whole-image attack is off-path and should transfer worse.
"""
import math, cv2, numpy as np, torch
import torch.nn.functional as F
from PIL import Image
from diffusers.utils import load_image
from diffusers.models import ControlNetModel
from diffusers import LCMScheduler
from insightface.app import FaceAnalysis
from pipeline_stable_diffusion_xl_instantid import draw_kps
from pipeline_stable_diffusion_xl_instantid_inpaint import StableDiffusionXLInstantIDInpaintPipeline
from faceswap import resize_img, prepareMaskAndPoseAndControlImage
from differentiable_arcface import DifferentiableArcFace

DEV="cuda"; SRC="examples/kaifu_resize.png"; TGT="examples/musk_resize.jpeg"
EPS=16/255; STEPS=200; C=200.0; LR=0.01; RAND_INIT=0.8
IP_SCALE=0.8   # strong swap baseline so protection effect is visible

app=FaceAnalysis(name="antelopev2", root="./", providers=["CUDAExecutionProvider","CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640,640))
def biggest(fs): return sorted(fs,key=lambda x:(x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]
def emb_of(img):
    f=app.get(cv2.cvtColor(np.array(img),cv2.COLOR_RGB2BGR))
    return (None,None) if not f else (lambda b:(b['embedding'],b['kps']))(biggest(f))
def cos(a,b): return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))

src_img=resize_img(load_image(SRC))
clean_emb, src_kps = emb_of(src_img)
arc=DifferentiableArcFace("./models/antelopev2/glintr100.onnx", DEV)
x01=torch.tensor(np.array(src_img).astype("float32").transpose(2,0,1)[None]/255.0, device=DEV)
theta=arc._theta(src_kps, x01.shape[-1], x01.shape[-2])

def attack(mode):
    with torch.no_grad():
        e_clean = arc.embed(x01*255, src_kps, theta) if mode=="face" else arc.embed_whole(x01*255)
    w=(torch.randn_like(x01)*RAND_INIT).requires_grad_(True)
    opt=torch.optim.Adam([w],lr=LR)
    best={"D":-1,"x":None}
    for s in range(STEPS):
        opt.zero_grad(set_to_none=True)
        delta=EPS*torch.tanh(w); x_adv=(x01+delta).clamp(0,1)
        e = arc.embed(x_adv*255, src_kps, theta) if mode=="face" else arc.embed_whole(x_adv*255)
        D=1-F.cosine_similarity(e.flatten(1), e_clean.flatten(1)).mean()
        loss=delta.flatten().norm(p=2) - C*D
        loss.backward(); opt.step()
        with torch.no_grad():
            if D.item()>best["D"]: best.update(D=D.item(), x=x_adv.detach().clone())
    adv=(best["x"][0].permute(1,2,0).clamp(0,1).cpu().numpy()*255).round().astype("uint8")
    Image.fromarray(adv).save(f"output/protected_{mode}.png")
    re_emb,_=emb_of(Image.fromarray(adv))   # what InstantID would actually read (face crop)
    print(f"[{mode:5}] optimizer D={best['D']:.3f} | re-detect face-crop ISM(vs clean)="
          f"{cos(re_emb, clean_emb):.4f}")
    return re_emb

face_reemb  = attack("face")
whole_reemb = attack("whole")

# ---- InstantID pipeline ----
controlnet=ControlNetModel.from_pretrained("./checkpoints/ControlNetModel", torch_dtype=torch.float16)
pipe=StableDiffusionXLInstantIDInpaintPipeline.from_pretrained("stabilityai/stable-diffusion-xl-base-1.0",
        controlnet=controlnet, torch_dtype=torch.float16); pipe.cuda()
pipe.scheduler=LCMScheduler.from_config(pipe.scheduler.config)
pipe.load_ip_adapter_instantid("./checkpoints/ip-adapter.bin")
pipe.load_lora_weights("./checkpoints/pytorch_lora_weights.safetensors"); pipe.fuse_lora()
pose=load_image(TGT); tinfo=biggest(app.get(cv2.cvtColor(np.array(pose),cv2.COLOR_RGB2BGR)))
imgs,pos=prepareMaskAndPoseAndControlImage(pose,tinfo,60,40,True); mask,pose_pre,ctrl=imgs
neg="(lowres, low quality, worst quality:1.2), (text:1.2), watermark, deformed, ugly, disfigured"
ST,MS=3,0.7
def run(emb,tag):
    out=pipe(prompt="",negative_prompt=neg,image_embeds=np.concatenate([emb]),control_image=ctrl,
        image=pose_pre,mask_image=mask,controlnet_conditioning_scale=0.8,strength=MS,
        ip_adapter_scale=IP_SCALE,num_inference_steps=int(math.ceil(ST/MS)),guidance_scale=0.0).images[0]
    x,y,w,h=pos; res=pose.copy(); res.paste(out.resize((w,h)),(x,y)); res.save(f"output/exp_swap_{tag}.png")
    se,_=emb_of(res)
    print(f"[swap-{tag:5}] output-face ISM vs source = " + ("no face" if se is None else f"{cos(se,clean_emb):.4f}"))

run(clean_emb, "clean")
run(face_reemb, "face")
run(whole_reemb,"whole")
print("saved output/exp_swap_{clean,face,whole}.png")
