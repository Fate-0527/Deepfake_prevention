import os as _os; _os.chdir(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))  # workspace root
# -*- coding: utf-8 -*-
"""Grid: protected sources vs their amplified perturbation, with Linf / L2 / PSNR.

Delta is recovered against the source preprocessed at each protected image's own
resolution using the pipeline's VaeImageProcessor (lanczos), so the numbers match
what the attack actually optimized.

Run: conda run -n qwen-edit python eval/cmp_noise_grid.py
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from diffusers.image_processor import VaeImageProcessor

SRC = "data/source.webp"
OUT = "results/cmp_noise_grid.png"
AMP = 10                      # fixed across panels so magnitudes stay comparable
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"

# (title, path, what it attacks, loss/config, verdict)
PANELS = [
    ("① 원본 source", SRC,
     "공격 없음",
     "보호 대상 원본",
     "기준선"),
    ("② VAE untargeted C=500", "data/protected_source_vae_c500.png",
     "VAE latent (파이프라인이 실제로 읽음)",
     "max D=1-cos(VAE(x'),VAE(x))\nε=12/255, C=500  →  D=0.914",
     "성공: latent 거의 직교"),
    ("③ VAE untargeted C=20", "data/protected_source_vae.png",
     "VAE latent (동일)",
     "동일하나 C=20\nL2(δ) 항이 이겨버림  →  D=0.359",
     "실패: 공격이 스스로 후퇴"),
    ("④ VAE targeted → target", "data/protected_source_totarget.png",
     "VAE latent → target 인물로 유도",
     "min D=1-cos(VAE(x'),VAE(target))\nε=16/255, C=200  →  D=0.348",
     "미달: 목표 0에 못 감"),
    ("⑤ VAE + ArcFace", "data/protected_source_arc.png",
     "VAE + ArcFace(glintr100)",
     "0.5·D_vae + 1.5·D_id\nID를 3배 가중",
     "ArcFace는 Qwen에 없음\n= 평가지표 직접 최적화"),
    ("⑥ PhotoGuard 논문 포팅", "data/protected_source.jpg",
     "VAE latent → 회색 이미지 (논문 방식)",
     "PGD, ε=16/255\n512² 최적화 → 업샘플 → JPEG",
     "붕괴: δ가 예산의 3배로 오염"),
]

proc = VaeImageProcessor(vae_scale_factor=16)   # same as pipeline (vae_scale_factor*2)
src_pil = Image.open(SRC).convert("RGB")


def clean_at(w, h):
    """source at (w,h) -> [0,1] HWC array.

    Same size as the source means the attack worked in native pixel space (no resample).
    Otherwise reproduce the pipeline's lanczos preprocess; it floors to a multiple of 16,
    so only sizes that already are one round-trip exactly.
    """
    if (w, h) == src_pil.size:
        return np.asarray(src_pil).astype(np.float32) / 255.0
    t = proc.preprocess(src_pil, h, w)                            # (1,3,h,w) in [-1,1]
    arr = (t[0].permute(1, 2, 0).float().numpy() * 0.5 + 0.5).clip(0, 1)
    assert arr.shape[:2] == (h, w), f"preprocess gave {arr.shape[:2]}, wanted {(h, w)}"
    return arr


cells = []
for title, path, target, cfg, verdict in PANELS:
    prot_pil = Image.open(path).convert("RGB")
    w, h = prot_pil.size
    prot = np.asarray(prot_pil).astype(np.float32) / 255.0
    clean = clean_at(w, h)                        # source at THIS panel's resolution

    if path == SRC:
        delta = np.zeros_like(prot)
        stats = f"{w}x{h}  (원본 해상도)"
    else:
        delta = prot - clean
        linf = np.abs(delta).max() * 255
        l2 = np.sqrt((delta ** 2).sum())
        mse = (delta ** 2).mean()
        psnr = 10 * np.log10(1.0 / mse) if mse > 0 else float("inf")
        stats = f"L∞={linf:.1f}/255   L2(δ)={l2:.1f}   PSNR={psnr:.1f}dB\n{w}x{h}"

    noise_vis = np.clip(0.5 + delta * AMP, 0, 1)
    cells.append((title, target, cfg, verdict, stats, prot_pil,
                  Image.fromarray((noise_vis * 255).round().astype(np.uint8))))

# ---- render ----
LM = 150                      # left margin for row labels
CW_, PAD = 320, 16
TITLE_H, MID, CAP_H = 34, 30, 172
ch = int(round(CW_ * cells[0][5].size[1] / cells[0][5].size[0]))
W = LM + len(cells) * CW_ + (len(cells) + 1) * PAD
H = 52 + TITLE_H + ch + MID + ch + CAP_H
canvas = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(canvas)
F_H1 = ImageFont.truetype(FONT, 24, index=0)
F_T = ImageFont.truetype(FONT, 17, index=0)
F_C = ImageFont.truetype(FONT, 13, index=0)
F_R = ImageFont.truetype(FONT, 15, index=0)

d.text((PAD, 14), "Qwen-Image-Edit VAE 보호 공격 비교 — 보호 이미지와 주입된 섭동",
       font=F_H1, fill="black")

y_img = 52 + TITLE_H
y_noise = y_img + ch + MID
y_cap = y_noise + ch + 8

# row labels
d.text((PAD, y_img + ch // 2 - 10), "보호 이미지", font=F_R, fill="black")
d.text((PAD, y_noise + ch // 2 - 26), f"섭동 δ  (×{AMP} 증폭)\n회색 = 변화 없음\n색 = 변화 방향",
       font=F_C, fill="#444")

for i, (title, target, cfg, verdict, stats, img, noise) in enumerate(cells):
    x = LM + PAD + i * (CW_ + PAD)
    d.text((x, 52 + 6), title, font=F_T, fill="black")
    canvas.paste(img.resize((CW_, ch), Image.LANCZOS), (x, y_img))
    canvas.paste(noise.resize((CW_, ch), Image.LANCZOS), (x, y_noise))

    yy = y_cap
    d.text((x, yy), "무엇을 공격:", font=F_C, fill="#888"); yy += 16
    for line in target.split("\n"):
        d.text((x, yy), line, font=F_C, fill="#111"); yy += 16
    yy += 4
    for line in cfg.split("\n"):
        d.text((x, yy), line, font=F_C, fill="#111"); yy += 16
    yy += 4
    for line in stats.split("\n"):
        d.text((x, yy), line, font=F_C, fill="#0a58a8"); yy += 16
    yy += 4
    color = "#b00020" if ("실패" in verdict or "붕괴" in verdict or "미달" in verdict
                          or "없음" in verdict) else "#0a7f35"
    for line in verdict.split("\n"):
        d.text((x, yy), line, font=F_C, fill=color); yy += 16

canvas.save(OUT)
print(f"saved {OUT}  ({W}x{H})")
