# 보호본 잠재를 얼굴 마스크 안/밖으로 나눠 cos 를 잰다(읽기 전용, CPU). 마스크 = attack_cw_vaesel.arcface_mask 와 같은 정의.
import os, sys, json, numpy as np, torch, cv2
from PIL import Image
from skimage import transform as trans
torch.set_grad_enabled(False); torch.set_num_threads(8)
E = "/data2/deepfake/exp256"
ids = ["img00000025","img00000010","img00000039","img00000006","img00000038","img00000017"]
ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)
def arcface_mask(kps, Lh, Lw):
    tf = trans.SimilarityTransform(); tf.estimate(kps.astype(np.float32), ARCFACE_DST)
    Minv = np.linalg.inv(tf.params); t = np.linspace(0, 2*np.pi, 240)
    tpl = np.stack([56 + 52*np.cos(t), 60 + 60*np.sin(t)], 1).astype(np.float32)
    poly = (Minv @ np.concatenate([tpl, np.ones((len(tpl), 1), np.float32)], 1).T).T[:, :2]
    m = np.zeros((Lh, Lw), np.uint8); cv2.fillPoly(m, [(poly/8.0).astype(np.int32)], 1); return m.astype(bool)
from insightface.app import FaceAnalysis
app = FaceAnalysis(name="antelopev2", root="/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap", providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(512, 512)); app.det_model.det_thresh = 0.05
def kps_of(path):
    bgr = cv2.imread(path)
    for d in [(512,512),(640,640),(1024,1024)]:
        app.det_model.det_size = d; f = app.get(bgr)
        if f: return sorted(f, key=lambda x:(x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]), reverse=True)[0].kps
from diffusers import AutoencoderKLFlux2, AutoencoderKLQwenImage
fv = AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-9B", subfolder="vae", torch_dtype=torch.float32).eval()
qv = AutoencoderKLQwenImage.from_pretrained("Qwen/Qwen-Image-Edit-2511", subfolder="vae", torch_dtype=torch.float32).eval()
def load(p): return torch.from_numpy(np.array(Image.open(p).convert("RGB"), np.float32)/255.).permute(2,0,1)[None]
def zf(x): return fv.encode(x*2-1).latent_dist.mode()[0]                     # C,h,w
def zq(x): return qv.encode((x*2-1).unsqueeze(2)).latent_dist.mode()[0, :, 0]
def cos(a, b): a, b = a.flatten(), b.flatten(); return float((a@b)/(a.norm()*b.norm()))
def split(z0, z1, m):
    m = torch.from_numpy(m)
    return cos(z1, z0), cos(z1[:, m], z0[:, m]), cos(z1[:, ~m], z0[:, ~m])
CELLS = [("FX035", f"{E}/runs/fxlad256_n6/out/main/FX035"), ("FX010", f"{E}/runs/fxlad256_n6/out/main/FX010"),
         ("FV010", f"{E}/runs/fxvo256_n6/out/main/FV010"), ("QX010", f"{E}/runs/qxlad256_n6/out/main/QX010"),
         ("T5 Qwen마스크.35", f"{E}/runs/t5_v035i005/out/main/V035_I005")]
extra = [("F_M(FLUX마스크.35)", f"{E}/runs/fluxvae256_v035i005/out/main/F_M_V035_I005"), ("F_N(FLUX해제.35)", f"{E}/runs/fluxvae256_v035i005/out/main/F_N_V035_I005"),
         ("Qwen M .35", f"{E}/runs/nomask256_v035i005/out/main/M_V035_I005"), ("Qwen N .35", f"{E}/runs/nomask256_v035i005/out/main/N_V035_I005")]
res = {}
for i in ids:
    src = f"{E}/src256/celeba/{i}.png"; x0 = load(src); k = kps_of(src)
    f0, q0 = zf(x0), zq(x0); m = arcface_mask(k, f0.shape[1], f0.shape[2]); mq = arcface_mask(k, q0.shape[1], q0.shape[2])
    res[i] = {"face_frac": float(m.mean())}
    for tag, d in CELLS + (extra if i == "img00000025" else []):
        p = f"{d}/{i}.png"
        if not os.path.exists(p): continue
        x1 = load(p)
        res[i][tag] = {"FLUX": split(f0, zf(x1), m), "Qwen": split(q0, zq(x1), mq)}
    print(i, json.dumps(res[i], ensure_ascii=False), flush=True)
json.dump(res, open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
