# -*- coding: utf-8 -*-
"""인코더 수준 탐침: 각 방어의 보호본이 '어느 인코더'를 움직이는가.

test200 소스 200장 × 방어 {DF-RAP, FS ε8, FS ε12, Initiative, Anti-Forgery, CMUA, Ours CW-8}.
각 합성 모델이 실제로 쓰는 인코더에 (원본 소스, 보호본)을 넣어 비교한다.
  신원 인코더 → cos(원본, 보호본)  (1 = 안 움직임)
  VAE        → ‖z_보호 − z_원본‖ / ‖z_원본‖  (0 = 안 움직임)
정렬 크롭은 원본 소스에서 검출한 kps 를 보호본에도 그대로 쓴다(검출 흔들림을 빼고 인코더 효과만 본다).
"""
import os, sys, csv, json, time, numpy as np, cv2, torch, torch.nn.functional as F

E = "/data2/deepfake/exp256"; P = "/data2/deepfake/DeepFake_Prevention/Prevention"
OUT = sys.argv[1]
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else 0
dev = "cuda"
METHODS = ["dfrap", "fs8", "fs12", "init", "anti", "cmua", "o800e8"]
ids = [r["pair_id"] for r in csv.DictReader(open(f"{E}/csv/clean_celeba_test200.csv"))]
if LIMIT: ids = ids[:LIMIT]

# ── 검출·정렬 + insightface 인식기 ─────────────────────────────────────────
from insightface.app import FaceAnalysis
from insightface.utils import face_align
from insightface.model_zoo import get_model
app = FaceAnalysis(name="antelopev2", root=f"{P}/InstantID-faceswap",
                   providers=["CPUExecutionProvider"], allowed_modules=["detection", "recognition"])
app.prepare(ctx_id=-1, det_size=(640, 640)); app.det_model.det_thresh = 0.02
rec_glint = app.models["recognition"]                        # antelopev2 glintr100 = InstantID
rec_r50 = get_model("/data2/deepfake/arcface_w600k_r50.onnx", providers=["CPUExecutionProvider"])
rec_r50.prepare(ctx_id=-1)                                   # w600k_r50 = 우리 CW 의 신원 항

# ── IRSE-101 (SimSwap·DiffFace 인코더 = FaceShield·DF-RAP 공격 대상) ──────────
sys.path.insert(0, P); sys.path.insert(0, f"{P}/SimSwap")
irse = torch.load("/data2/deepfake/irse101.tar", map_location=dev, weights_only=False).eval()
IM, IS = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1), torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
def f_irse(rgb01):            # 전체 이미지 ImageNet 정규화 → nearest 112 (FS·DiffFace·DF-RAP 의 SimSwap 경로)
    return irse(F.interpolate((rgb01 - IM) / IS, size=(112, 112), mode="nearest")).flatten(1)

# ── BlendFace iresnet100 (BlendSwap 의 Z_e) ────────────────────────────────
B_ROOT = f"{P}/BlendFace/swapping"; cwd = os.getcwd(); os.chdir(B_ROOT); sys.path.insert(0, B_ROOT)
from blendswap import BlendSwap
_bs = BlendSwap(); _bs.load_state_dict(torch.load(f"{P}/BlendFace/checkpoints/blendswap.pth", map_location="cpu"))
os.chdir(cwd)
z_blend = _bs.Z_e.eval().to(dev); del _bs
def f_blend(al_rgb01):        # norm_crop 112, ToTensor [0,1] (swap_blendswap_pair.py 와 같음)
    return z_blend(al_rgb01)

# ── glint360k_r100 (DiffSwap) ──────────────────────────────────────────────
sys.path.insert(0, f"{P}/no_prompt_image_edit/DiffSwap/src/arcface_torch")
from backbones import get_model as _gm
g360 = _gm("r100", dropout=0.0, fp16=False, num_features=512)
g360.load_state_dict(torch.load(f"{P}/no_prompt_image_edit/DiffSwap/checkpoints/glint360k_r100.pth", map_location="cpu"), strict=False)
g360 = g360.eval().to(dev)
def f_g360(al_rgb01):         # 정렬 크롭 112 → [-1,1] (DiffSwap face_embedder 규약)
    return g360(al_rgb01 * 2 - 1)

# ── VAE: Qwen-Image-Edit (2509·2511) / FLUX.2 (Klein 4B·9B) ─────────────────
from diffusers import AutoencoderKLQwenImage, AutoencoderKLFlux2
vq = AutoencoderKLQwenImage.from_pretrained("Qwen/Qwen-Image-Edit-2511", subfolder="vae", torch_dtype=torch.float32).to(dev).eval()
vf = AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-klein-9B", subfolder="vae", torch_dtype=torch.float32).to(dev).eval()
def f_vq(rgb01): return vq.encode((rgb01 * 2 - 1).unsqueeze(2)).latent_dist.mode().flatten(1)
def f_vf(rgb01): return vf.encode(rgb01 * 2 - 1).latent_dist.mode().flatten(1)

T = lambda a: torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1)[None].float().div(255).to(dev)
cos = lambda a, b: float(F.cosine_similarity(a.float(), b.float()).item())
rel = lambda a, b: float(((a - b).norm() / b.norm()).item())
def nfeat(rec, al_bgr):
    v = rec.get_feat(al_bgr).flatten(); return v / np.linalg.norm(v)

def feats(bgr, kps):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    al = face_align.norm_crop(bgr, landmark=kps, image_size=112)
    al_rgb = cv2.cvtColor(al, cv2.COLOR_BGR2RGB)
    with torch.no_grad():
        return {"irse": f_irse(T(rgb)), "blend": f_blend(T(al_rgb)), "g360": f_g360(T(al_rgb)),
                "glint": nfeat(rec_glint, al), "r50": nfeat(rec_r50, al),
                "vq": f_vq(T(rgb)), "vf": f_vf(T(rgb))}

def compare(a, b):
    o = {}
    for k in ("irse", "blend", "g360"): o[k] = cos(a[k], b[k])
    for k in ("glint", "r50"): o[k] = float(np.dot(a[k], b[k]))
    for k in ("vq", "vf"): o[k] = rel(b[k], a[k])
    return o

rows = []; t0 = time.time(); skip = 0
for n, i in enumerate(ids):
    src = cv2.imread(f"{E}/src256/celeba/{i}.png")
    fs = app.det_model.detect(src, max_num=0, metric="default")[1]
    if fs is None or len(fs) == 0: skip += 1; continue
    bb = app.det_model.detect(src, max_num=0, metric="default")[0]
    j = int(np.argmax((bb[:, 2] - bb[:, 0]) * (bb[:, 3] - bb[:, 1])))   # 가장 큰 얼굴
    kps = fs[j]
    f0 = feats(src, kps)
    for m in METHODS:
        p = f"{E}/prot/celeba/{m}/{i}.png"
        if not os.path.exists(p): continue
        rows.append({"id": i, "method": m, **compare(f0, feats(cv2.imread(p), kps))})
    if n % 20 == 0: print(f"[{time.time()-t0:5.0f}s] {n}/{len(ids)}", flush=True)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(f"wrote {OUT} rows={len(rows)} skip_nodet={skip} {time.time()-t0:.0f}s")
