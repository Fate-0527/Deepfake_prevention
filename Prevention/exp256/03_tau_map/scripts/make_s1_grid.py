# -*- coding: utf-8 -*-
"""1단계 육안 판정 그리드.
- overview : 49칸을 한 장에. 같은 이미지 1장의 확대 크롭을 τ 격자 위치에 배치해
             노이즈가 어디서부터 보이는지 지도처럼 본다.
- detail   : 조합 하나당 6장 × (원본/보호본/확대/차분) 상세 그리드.
"""
import os, sys, glob, json
import numpy as np
from PIL import Image, ImageDraw, ImageFont

E = "/data2/deepfake/exp256"
TV = [1.00,0.90,0.80,0.70,0.60,0.50,0.40]
TI = [-0.05,-0.15,-0.25,-0.35,-0.45,-0.55,-0.65]
tag = lambda v,i: f"V{int(round(v*100)):03d}I{int(round(abs(i)*100)):02d}"
IDS = [l.strip() for l in open(f"{E}/val/ids6.txt") if l.strip()]

def font(sz):
    for p in ("/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
              "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if os.path.exists(p):
            try: return ImageFont.truetype(p, sz)
            except Exception: pass
    return ImageFont.load_default()

def p8(a, b): return 100*float((np.abs(a-b) > 8).mean())

def overview(sid, crop=96, zoom=3):
    """같은 이미지의 확대 크롭을 7x7 격자 위치에 깔아 경계를 눈으로 찾는다."""
    o = np.asarray(Image.open(f"{E}/src256/celeba/{sid}.png").convert("RGB"), np.float32)
    H, W = o.shape[:2]; y0, x0 = (H-crop)//2, (W-crop)//2
    C = crop*zoom; PAD, LEFT, TOP = 8, 120, 86
    cv = Image.new("RGB", (LEFT + len(TI)*(C+PAD) + PAD, TOP + len(TV)*(C+PAD) + PAD), (18,18,22))
    dr = ImageDraw.Draw(cv); f1, f2, f3 = font(22), font(16), font(13)
    dr.text((10, 10), f"τ 격자 육안 지도 — {sid}  (얼굴 중앙 {crop}px, {zoom}배 확대)", font=f1, fill=(255,255,255))
    dr.text((10, 40), "각 칸 숫자 = >8/255 화소 비율(%). 가시성 임계 ≈ 1%", font=f3, fill=(150,160,180))
    for ci, i in enumerate(TI):
        dr.text((LEFT + ci*(C+PAD) + C//2 - 28, TOP-24), f"τ_id {i:.2f}", font=f2, fill=(190,200,220))
    for ri, v in enumerate(TV):
        dr.text((8, TOP + ri*(C+PAD) + C//2 - 10), f"τ_vae\n {v:.2f}", font=f2, fill=(190,200,220))
        for ci, i in enumerate(TI):
            p = f"{E}/s1/{tag(v,i)}/{sid}.png"
            if not os.path.exists(p): continue
            a = np.asarray(Image.open(p).convert("RGB"), np.float32)
            im = Image.fromarray(a[y0:y0+crop, x0:x0+crop].astype(np.uint8)).resize((C,C), Image.NEAREST)
            x, y = LEFT + ci*(C+PAD), TOP + ri*(C+PAD)
            cv.paste(im, (x, y))
            r = p8(o, a)
            col = (255,120,120) if r >= 1.0 else (160,220,160)
            dr.rectangle([x, y+C-20, x+62, y+C], fill=(0,0,0))
            dr.text((x+4, y+C-19), f"{r:.2f}%", font=f3, fill=col)
    out = f"{E}/results/s1_overview_{sid}.png"; cv.save(out); return out

def detail(v, i, crop=96, zoom=3, amp=10):
    t = tag(v,i); C = crop*zoom; PAD, TOP = 10, 92
    cols = ["원본", "보호본", f"확대 ×{zoom}", f"차분 ×{amp}"]
    cv = Image.new("RGB", (PAD + len(cols)*(C+PAD), TOP + len(IDS)*(C+PAD) + PAD), (18,18,22))
    dr = ImageDraw.Draw(cv); f1, f2, f3 = font(22), font(15), font(13)
    st = json.load(open(f"{E}/s1/{t}/{IDS[0]}.json")) if os.path.exists(f"{E}/s1/{t}/{IDS[0]}.json") else {}
    dr.text((PAD, 10), f"{t}   τ_vae={v:.2f}  τ_id={i:.2f}", font=f1, fill=(255,255,255))
    ps = []
    for sid in IDS:
        p = f"{E}/s1/{t}/{sid}.png"
        if os.path.exists(p):
            o = np.asarray(Image.open(f"{E}/src256/celeba/{sid}.png").convert("RGB"), np.float32)
            ps.append(p8(o, np.asarray(Image.open(p).convert("RGB"), np.float32)))
    dr.text((PAD, 44), f">8/255 평균 {np.mean(ps):.2f}%   c={st.get('c',float('nan')):.1f}  "
                       f"L2={st.get('L2',float('nan')):.2f}  Linf={st.get('Linf',float('nan')):.0f}",
            font=f2, fill=(170,180,200))
    for ci, c in enumerate(cols):
        dr.text((PAD + ci*(C+PAD) + 4, 68), c, font=f3, fill=(150,160,180))
    for ri, sid in enumerate(IDS):
        o = np.asarray(Image.open(f"{E}/src256/celeba/{sid}.png").convert("RGB"), np.float32)
        p = f"{E}/s1/{t}/{sid}.png"
        if not os.path.exists(p): continue
        a = np.asarray(Image.open(p).convert("RGB"), np.float32)
        d = np.abs(a-o); H, W = o.shape[:2]; y0, x0 = (H-crop)//2, (W-crop)//2
        y = TOP + ri*(C+PAD)
        cells = [Image.fromarray(o.astype(np.uint8)).resize((C,C), Image.LANCZOS),
                 Image.fromarray(a.astype(np.uint8)).resize((C,C), Image.LANCZOS),
                 Image.fromarray(a[y0:y0+crop, x0:x0+crop].astype(np.uint8)).resize((C,C), Image.NEAREST),
                 Image.fromarray(np.clip(d*amp,0,255).astype(np.uint8)).resize((C,C), Image.NEAREST)]
        for ci, im in enumerate(cells):
            cv.paste(im, (PAD + ci*(C+PAD), y))
    out = f"{E}/results/s1_detail_{t}.png"; cv.save(out); return out

if __name__ == "__main__":
    os.makedirs(f"{E}/results", exist_ok=True)
    if sys.argv[1:] and sys.argv[1] == "overview":
        for sid in (sys.argv[2:] or IDS): print(overview(sid))
    else:
        for v in TV:
            for i in TI: detail(v, i)
        print(f"상세 그리드 {len(TV)*len(TI)}장 -> results/s1_detail_*.png")
