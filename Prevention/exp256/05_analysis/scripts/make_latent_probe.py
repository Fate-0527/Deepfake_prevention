# -*- coding: utf-8 -*-
"""[1차 선별] 잠재 상한 실험 — τ_vae 를 더 낮추는 게 의미가 있는가.

공격을 돌리지 않는다. 원본 1024 를 VAE 로 인코딩한 뒤 **얼굴영역 잠재를 직접**
목표 코사인까지 비틀고 디코딩해 소스 이미지를 만든다. 화소 예산이 무한대인
상한 조건이다. 여기서도 스왑 출력 신원이 안 바뀌면 τ_vae 를 아무리 낮춰도 안 된다.

방향 2종:
  rand — phi0 에 직교하는 가우시안 방향. 코사인 제약만 있는 우리 공격에 대응
  ident— 다른 신원의 같은 영역 잠재 방향. 의미적으로 가장 센 방향(상한의 상한)

왕복 손실: 디코딩한 PNG 를 파이프라인이 다시 인코딩하므로 목표 코사인이 그대로
남지 않는다. 그래서 저장 후 **실제로 남은 코사인을 다시 재서** 같이 기록한다.
이 값이 상한 해석의 근거다.
"""
import os, sys, json, math, argparse
import numpy as np, cv2, torch
from PIL import Image
from skimage import transform as trans
from diffusers import AutoencoderKLQwenImage
from diffusers.image_processor import VaeImageProcessor
from insightface.app import FaceAnalysis

E   = "/data2/deepfake/exp256"
SRC = "/data2/deepfake/face_swap_dataset/source_celeba"
IR  = "/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap"

ARCFACE_DST = np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],
                        [41.5493,92.3655],[70.7299,92.2041]], dtype=np.float32)

def arcface_mask(kps, Lh, Lw):
    tf = trans.SimilarityTransform(); tf.estimate(kps.astype(np.float32), ARCFACE_DST)
    Minv = np.linalg.inv(tf.params); t = np.linspace(0, 2*np.pi, 240)
    tpl = np.stack([56+52*np.cos(t), 60+60*np.sin(t)], 1).astype(np.float32)
    poly = (Minv @ np.concatenate([tpl, np.ones((len(tpl),1), np.float32)],1).T).T[:,:2]
    m = np.zeros((Lh,Lw), np.uint8); cv2.fillPoly(m,[(poly/8.0).astype(np.int32)],1)
    return m.astype(bool)

def calc_dim(area, ratio):
    w = math.sqrt(area*ratio); h = w/ratio
    return round(w/32)*32, round(h/32)*32

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids_file", required=True)
    ap.add_argument("--out_dir",  required=True)
    ap.add_argument("--taus", default="0.65,0.50,0.35,0.20")
    ap.add_argument("--dirs", default="rand,ident")
    ap.add_argument("--donor_shift", type=int, default=7)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=7730)
    a = ap.parse_args()
    dev = f"cuda:{a.gpu}"
    taus = [float(x) for x in a.taus.split(",")]
    dirs = a.dirs.split(",")
    os.makedirs(a.out_dir, exist_ok=True)

    ids = [l.strip() for l in open(a.ids_file) if l.strip()]
    print(f"[probe] {len(ids)}장 × τ {taus} × 방향 {dirs}", flush=True)

    app = FaceAnalysis(name="antelopev2", root=IR, providers=["CPUExecutionProvider"],
                       allowed_modules=["detection"])
    app.prepare(ctx_id=-1, det_size=(512,512))
    def kps_of(bgr):
        for d in [(512,512),(640,640),(1024,1024)]:
            app.det_model.det_size = d
            f = app.get(bgr)
            if f:
                f = sorted(f, key=lambda x:(x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]), reverse=True)
                return f[0].kps.astype(np.float32)
        raise RuntimeError("no face")

    print("[probe] VAE 로드...", flush=True)
    vae = AutoencoderKLQwenImage.from_pretrained("Qwen/Qwen-Image-Edit-2511", subfolder="vae",
                                                 torch_dtype=torch.float32).to(dev).eval()
    vae.requires_grad_(False)
    proc = VaeImageProcessor(vae_scale_factor=8)

    def enc_pil(pil, H, W):
        t = proc.preprocess(pil, H, W).to(dev)          # [-1,1]
        return vae.encode(t.unsqueeze(2)).latent_dist.mode()
    def toks(z, m):
        return z[:,:,0].permute(0,2,3,1)[:,m].flatten(1)
    cos = lambda x,y: float(torch.nn.functional.cosine_similarity(x,y).mean().item())

    g = torch.Generator(device=dev).manual_seed(a.seed)
    rows = []
    for i, sid in enumerate(ids):
        p = f"{SRC}/{sid}.png"
        pil = Image.open(p).convert("RGB")
        vw, vh = calc_dim(1024*1024, pil.size[0]/pil.size[1])
        Lh, Lw = vh//8, vw//8
        m = torch.from_numpy(arcface_mask(kps_of(cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)), Lh, Lw)).to(dev)
        if m.sum() == 0: m = torch.ones((Lh,Lw), dtype=torch.bool, device=dev)

        with torch.no_grad():
            z0   = enc_pil(pil, vh, vw)
            phi0 = toks(z0, m)                                   # (1, N*16)
            n0   = phi0.norm()

            donor_sid = ids[(i + a.donor_shift) % len(ids)]
            zd   = enc_pil(Image.open(f"{SRC}/{donor_sid}.png").convert("RGB"), vh, vw)
            phid = toks(zd, m)

            for dname in dirs:
                raw = (torch.randn(phi0.shape, generator=g, device=dev, dtype=phi0.dtype)
                       if dname == "rand" else (phid - phi0))
                if float(raw.norm()) < 1e-6:
                    raise RuntimeError(f"{sid}: {dname} 방향이 영벡터 "
                                       f"(donor={donor_sid}). donor_shift 를 바꿔라")
                perp = raw - (raw*phi0).sum()/ (phi0*phi0).sum() * phi0
                if float(perp.norm()) < 1e-6:
                    raise RuntimeError(f"{sid}: {dname} 방향이 phi0 와 평행하다")
                perp = perp / perp.norm()
                u0   = phi0 / n0
                for tau in taus:
                    s = math.sqrt(max(0.0, 1.0 - tau*tau))
                    phin = (tau*u0 + s*perp) * n0
                    z = z0.clone()
                    buf = z[:,:,0].permute(0,2,3,1).contiguous()  # (1,Lh,Lw,C)
                    buf[:, m] = phin.view(buf[:, m].shape)
                    z[:,:,0] = buf.permute(0,3,1,2)
                    img = vae.decode(z).sample[:,:,0]
                    arr = ((img.clamp(-1,1)+1)/2*255).round().byte()[0].permute(1,2,0).cpu().numpy()
                    tag = f"{dname}{int(round(tau*100)):03d}"
                    op  = f"{a.out_dir}/{sid}_{tag}.png"
                    Image.fromarray(arr).save(op)
                    # 왕복 후 실제로 남은 코사인 (파이프라인이 볼 값)
                    z2 = enc_pil(Image.open(op).convert("RGB"), vh, vw)
                    rows.append({"sid":sid,"dir":dname,"tau_target":tau,
                                 "cos_latent":cos(phin, phi0),
                                 "cos_roundtrip":cos(toks(z2,m), phi0),
                                 "donor":donor_sid,"mask_px":int(m.sum()),"png":op})
                    print(f"  {sid} {tag}  목표 {tau:.2f}  왕복후 {rows[-1]['cos_roundtrip']:.4f}", flush=True)
        if (i+1) % 5 == 0: print(f"[probe] {i+1}/{len(ids)}", flush=True)

    jp = f"{a.out_dir}/probe.json"
    json.dump(rows, open(jp,"w"), indent=2, ensure_ascii=False)
    print(f"[probe] 저장 {jp}  ({len(rows)}행)", flush=True)

if __name__ == "__main__":
    main()
