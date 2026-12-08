import sys, os, math, glob, cv2, numpy as np, torch
from PIL import Image
sys.path.insert(0, '/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diffusers.utils import load_image
from diffusers.models import ControlNetModel
from diffusers import LCMScheduler
from insightface.app import FaceAnalysis
from pipeline_stable_diffusion_xl_instantid_inpaint import StableDiffusionXLInstantIDInpaintPipeline
from faceswap import resize_img, prepareMaskAndPoseAndControlImage
app = FaceAnalysis(name='antelopev2', root='./', providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))
try: app.det_model.det_thresh=0.05
except Exception: pass
def face_emb_of(path):
    fi=app.get(cv2.cvtColor(np.array(resize_img(load_image(path))), cv2.COLOR_RGB2BGR))
    if not fi: return None
    fi=sorted(fi, key=lambda x:(x['bbox'][2]-x['bbox'][0])*x['bbox'][3]-x['bbox'][1])[-1]
    return fi['embedding']
controlnet=ControlNetModel.from_pretrained('./checkpoints/ControlNetModel', torch_dtype=torch.float16, use_safetensors=True)
pipe=StableDiffusionXLInstantIDInpaintPipeline.from_pretrained('stabilityai/stable-diffusion-xl-base-1.0', controlnet=controlnet, torch_dtype=torch.float16)
pipe.cuda(); pipe.scheduler=LCMScheduler.from_config(pipe.scheduler.config)
pipe.load_ip_adapter_instantid('./checkpoints/ip-adapter.bin'); pipe.load_lora_weights('./checkpoints/pytorch_lora_weights.safetensors'); pipe.fuse_lora()
pose_image=load_image(os.environ['TARGET'])
pfi=app.get(cv2.cvtColor(np.array(pose_image), cv2.COLOR_RGB2BGR))
pfi=sorted(pfi, key=lambda x:(x['bbox'][2]-x['bbox'][0])*x['bbox'][3]-x['bbox'][1])[-1]
images, position = prepareMaskAndPoseAndControlImage(pose_image, pfi, 60, 40, True)
mask, pose_pp, control_image = images
NEG='(lowres, low quality, worst quality:1.2), (text:1.2), watermark, deformed, ugly, disfigured'
def swap(src_path, out_path):
    emb=face_emb_of(src_path)
    if emb is None: print('NODET', src_path, flush=True); return False
    img=pipe(prompt='', negative_prompt=NEG, image_embeds=emb, control_image=control_image, image=pose_pp,
             mask_image=mask, controlnet_conditioning_scale=0.8, strength=0.7, ip_adapter_scale=0.3,
             num_inference_steps=int(math.ceil(3/0.7)), guidance_scale=0.0).images[0]
    x,y,w,h=position; img=img.resize((w,h)); pose2=pose_image.copy(); pose2.paste(img,(x,y)); pose2.save(out_path)
    return True
SRC_DIR=os.environ['SRC_DIR']; OUT=os.environ['OUT']; os.makedirs(OUT,exist_ok=True)
for p in sorted(glob.glob(SRC_DIR+'/*.png')):
    sid=os.path.splitext(os.path.basename(p))[0]; outp=f'{OUT}/{sid}.png'
    if os.path.exists(outp): continue
    try:
        ok=swap(p, outp); print('IID', sid, 'ok' if ok else 'nodet', flush=True)
    except Exception as e:
        print('FAIL', sid, repr(e)[:120], flush=True)
print('IID_BATCH_DONE', flush=True)
