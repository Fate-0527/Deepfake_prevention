# -*- coding: utf-8 -*-
"""2-TERM ensemble CW-L2 (백본 앙상블판).

손실 항은 정확히 2개:
  ① s_vae : Qwen VAE 얼굴영역 latent 코사인
  ② s_arc : ArcFace 임베딩 코사인 — 단, **백본 앙상블 + EOT(리사이즈 + 정렬지터)** 의 기대값

백본 B = { glintr100(iresnet100 65M), SimSwap netArc(=FaceShield arcface50/100, 52M) }
  * 세 체크포인트(FaceShield arcface50/100, SimSwap netArc)는 sha256 동일함을 검증함.
  * 따라서 이 구성은 FaceShield/DF-RAP/TAFIM 과 동일한 화이트박스 조건.
  * 두 백본 모두 동일한 5점 정렬 112 크롭을 쓰되, 각자의 정규화를 적용.

τ_arc 는 신원 임계가 아니라 **전이 갭 마진**: 고정 kps 정렬 → 실제 검출 정렬 전환 시
s_arc 가 약 +0.57 회복되는 것을 실측했으므로 τ_arc ≈ 0.30 − 0.57 = −0.27, 안전계수 포함 −0.5.
"""
import os, sys, glob, json, time, random, numpy as np, torch, torch.nn.functional as F
from tqdm import tqdm
from PIL import Image
from diffusers import AutoencoderKLQwenImage
sys.path.append("/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap")
from differentiable_arcface import DifferentiableArcFace

DEV = "cuda:0"; torch.cuda.set_device(0)
ARC_ONNX = "/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap/models/antelopev2/glintr100.onnx"
NETARC   = "/data2/deepfake/DeepFake_Prevention/Prevention/SimSwap/arcface_model/arcface_checkpoint.tar"

TAU_VAE = float(os.environ.get("TAU_VAE", "0.10"))
TAU_ARC = float(os.environ.get("TAU_ARC", "-0.50"))
KAPPA   = float(os.environ.get("KAPPA", "0.05"))
LAM_VAE = float(os.environ.get("LAM_VAE", "0.25"))
LAM_ARC = float(os.environ.get("LAM_ARC", "1.0"))
STEPS   = int(os.environ.get("STEPS", "200")); BSEARCH = int(os.environ.get("BSEARCH", "3"))
C_INIT  = float(os.environ.get("C_INIT", "3e4")); LR = 0.01; ETA = 4/255
EOT_K   = int(os.environ.get("EOT_K", "4")); EOT_MIN = float(os.environ.get("EOT_MIN", "0.25"))
JIT     = float(os.environ.get("KPS_JITTER", "1.5"))     # 정렬 지터 σ (px)
USE_GLINT = int(os.environ.get("USE_GLINT", "1")); USE_NET = int(os.environ.get("USE_NET", "1"))
SRC_DIR = os.environ["SRC_DIR"]; MASK_DIR = os.environ["MASK_DIR"]; OUT_DIR = os.environ["OUT_DIR"]
os.makedirs(OUT_DIR, exist_ok=True); LIMIT = int(os.environ.get("LIMIT", "0"))

vae = AutoencoderKLQwenImage.from_pretrained("Qwen/Qwen-Image-Edit-2511", subfolder="vae",
                                             torch_dtype=torch.float32).to(DEV).eval()
vae.requires_grad_(False)
def venc(t): return vae.encode((t*2-1).unsqueeze(2)).latent_dist.mode()
def grid(z): return z[:, :, 0] if z.dim() == 5 else z

arc = DifferentiableArcFace(ARC_ONNX, DEV)
sys.path.insert(0, "/data2/deepfake/DeepFake_Prevention/Prevention/SimSwap")
netArc = torch.load(NETARC, map_location=DEV, weights_only=False).eval()
for p in netArc.parameters(): p.requires_grad_(False)
IMN_M = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
IMN_S = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)

def align(xp, theta):                      # xp in [0,1] -> aligned (1,3,112,112) in [0,1]
    g = F.affine_grid(theta, [xp.shape[0], 3, 112, 112], align_corners=False)
    return F.grid_sample(xp, g, mode="bilinear", padding_mode="border", align_corners=False)

def emb_glint(xp, theta):                  # glintr100 규약: [-1,1]
    return arc.net(((align(xp, theta) * 255.) / 255. - 0.5) / 0.5).reshape(xp.shape[0], -1)

def emb_net(xp, theta):                    # SimSwap netArc 규약: ImageNet 정규화 (정품 파이프라인과 동일)
    return netArc((align(xp, theta) - IMN_M) / IMN_S).flatten(1)

def eot_resize(xp):                        # 리사이즈 왕복 (저역통과)
    if EOT_K <= 1: return [xp]
    H, W = xp.shape[-2:]; outs = [xp]
    for _ in range(EOT_K - 1):
        s = random.uniform(EOT_MIN, 1.0); h2 = max(32, int(H*s)); w2 = max(32, int(W*s))
        outs.append(F.interpolate(F.interpolate(xp, size=(h2, w2), mode="bilinear", align_corners=False),
                                  size=(H, W), mode="bilinear", align_corners=False))
    return outs

BACKBONES = ([('glint', emb_glint)] if USE_GLINT else []) + ([('net', emb_net)] if USE_NET else [])
print(f"[2term-ens] tau_vae={TAU_VAE} tau_arc={TAU_ARC} lam={LAM_VAE}:{LAM_ARC} "
      f"backbones={[b for b,_ in BACKBONES]} EOT_K={EOT_K} jitter={JIT}px STEPS={STEPS}", flush=True)

srcs = sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(f"{SRC_DIR}/*.png"))
if LIMIT: srcs = srcs[:LIMIT]
SHARD = int(os.environ.get("SHARD", "0")); NSHARD = int(os.environ.get("NSHARD", "1"))
srcs = srcs[SHARD::NSHARD]
print(f"[shard {SHARD}/{NSHARD}] {len(srcs)} imgs", flush=True)

def run_one(sid):
    outp = f"{OUT_DIR}/{sid}.png"; outj = f"{OUT_DIR}/{sid}.json"
    if os.path.exists(outp) and os.path.exists(outj): return
    img = Image.open(f"{SRC_DIR}/{sid}.png").convert("RGB"); W, H = img.size
    x = torch.from_numpy(np.array(img, dtype="float32")/255.).permute(2, 0, 1)[None].to(DEV)
    npz = np.load(f"{MASK_DIR}/{sid}.npz")
    lm = torch.from_numpy(npz["arcface"]).to(DEV); kps = npz["kps"].astype("float32")
    theta0 = arc._theta(kps, W, H)
    thetas = [theta0] + [arc._theta(kps + np.random.randn(*kps.shape).astype("float32")*JIT, W, H)
                         for _ in range(EOT_K - 1)]
    with torch.no_grad():
        phi = grid(venc(x)).permute(0, 2, 3, 1)[:, lm].flatten(1)
        e0 = {n: f(x, theta0).detach() for n, f in BACKBONES}      # 기준 임베딩은 clean 정렬

    def s_vae(xp):
        return F.cosine_similarity(grid(venc(xp)).permute(0, 2, 3, 1)[:, lm].flatten(1), phi).mean()

    def s_arc(xp):                # 백본 × EOT(리사이즈 + 정렬지터) 기대값
        views = eot_resize(xp); tot = 0.; n = 0
        for k, t in enumerate(views):
            th = thetas[k % len(thetas)]
            for name, f in BACKBONES:
                tot = tot + F.cosine_similarity(f(t, th).float(), e0[name].float()).mean(); n += 1
        return tot / max(n, 1)

    best = {"cost": float("inf"), "x": None, "sv": None, "sa": None}
    fb = {"viol": float("inf"), "x": None, "sv": None, "sa": None}   # 폴백: 위반량 최소 해
    lo, hi, c = 0.0, float("inf"), C_INIT; t0 = time.time()
    for b in range(BSEARCH):
        x0 = (x + torch.empty_like(x).uniform_(-ETA, ETA)).clamp(1e-6, 1-1e-6)
        w = torch.atanh(2*x0 - 1).requires_grad_(True)
        opt = torch.optim.Adam([w], lr=LR); ok_any = False
        pbar = tqdm(range(STEPS), desc=f"{sid} r{b}", leave=False, mininterval=5.0, ncols=100)
        for _st in pbar:
            opt.zero_grad(set_to_none=True)
            xp = 0.5*(torch.tanh(w) + 1); d = xp - x
            sv = s_vae(xp) if LAM_VAE > 0 else torch.zeros((), device=DEV)
            sa = s_arc(xp) if LAM_ARC > 0 else torch.zeros((), device=DEV)
            cost = (d*d).sum()
            margin = (LAM_VAE*torch.clamp(sv - TAU_VAE, min=-KAPPA)
                      + LAM_ARC*torch.clamp(sa - TAU_ARC, min=-KAPPA))
            (cost + c*margin).backward(); opt.step()
            if _st % 20 == 0:
                pbar.set_postfix(sv=f"{sv.item():.3f}", sa=f"{sa.item():.3f}", L2=f"{float(cost)**0.5:.1f}")
            with torch.no_grad():
                viol = max(sv.item()-TAU_VAE, 0.) + max(sa.item()-TAU_ARC, 0.)
                if viol < fb["viol"]:
                    fb.update(viol=viol, x=xp.detach().clone(), sv=sv.item(), sa=sa.item())
                ok = ((sv.item() <= TAU_VAE) or LAM_VAE == 0) and ((sa.item() <= TAU_ARC) or LAM_ARC == 0)
                if ok and float(cost) < best["cost"]:
                    best.update(cost=float(cost), x=xp.detach().clone(), sv=sv.item(), sa=sa.item())
                    ok_any = True
        if ok_any: hi = min(hi, c); c = (lo + hi)/2
        else: lo = max(lo, c); c = (lo + hi)/2 if hi < float("inf") else c*10
        print(f"  r{b}: c={c:.3g} sv={sv.item():.3f} sa={sa.item():.3f} "
              f"{'OK' if ok_any else 'fail'} ({time.time()-t0:.0f}s)", flush=True)
    if best["x"] is not None:
        xadv = best["x"]; used = "strict"
    elif fb["x"] is not None:                 # 제약 미충족이어도 최선해 사용 (δ=0 무보호 방지)
        xadv = fb["x"]; best.update(sv=fb["sv"], sa=fb["sa"]); used = f"fallback(viol={fb['viol']:.4f})"
    else:
        xadv = x; used = "none"
    d = xadv - x
    Image.fromarray((xadv[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()*255).round().astype("uint8")).save(outp)
    rec = dict(src=sid, tau_vae=TAU_VAE, tau_arc=TAU_ARC, lam_vae=LAM_VAE, lam_arc=LAM_ARC,
               backbones=[b for b, _ in BACKBONES], jitter=JIT,
               s_vae=best["sv"], s_arc=best["sa"], mode=used, L2=float(d.flatten().norm()),
               Linf=float(d.abs().max()*255), success=best["x"] is not None, secs=round(time.time()-t0))
    json.dump(rec, open(outj, "w"), indent=1)
    print(f"[{sid}] s_vae={best['sv']} s_arc={best['sa']} L2={rec['L2']:.1f} mode={used}", flush=True)

for s in tqdm(srcs, desc="images", ncols=100): run_one(s)
print("ENS2 ATTACK DONE", flush=True)
