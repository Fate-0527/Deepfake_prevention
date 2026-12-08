# -*- coding: utf-8 -*-
"""전체 체인 육안 그리드: 소스 원본 · 보호본 · 타깃 · 원본합성 · 보호본합성
사용: make_grid.py <칸이름> [모델...]   예) make_grid.py T001 qwen2511 klein9b
"""
import sys, os, csv, json, math
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
E="/data2/deepfake/exp256"; R=f"{E}/runs/attn_cw"
SRC="/data2/deepfake/face_swap_dataset/source_celeba"; TP="/data2/deepfake/face_swap_dataset/target_celeba"
CLEAN=f"{E}/runs/tau_grid_1024/swaps"          # 원본 합성(clean) 재사용
CELL=sys.argv[1]
MODELS=sys.argv[2:] or ["qwen2511","klein9b"]
tg={r[0]:os.path.basename(r[2]) for r in list(csv.reader(open(f"{E}/csv/clean_celeba.csv")))[1:]}
ids=[r[0] for r in list(csv.reader(open(f"{R}/pairs_grid.csv")))[1:]]
FB="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc";FR="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
fb=ImageFont.truetype(FB,23,index=1);fr=ImageFont.truetype(FR,17,index=1);fs=ImageFont.truetype(FR,13,index=1)
C=270;PAD=6;HDR=78;LAB=42
made=[]
for m in MODELS:
    COLS=[("① 소스 원본",   lambda i: f"{SRC}/{i}.png",                 (90,90,100)),
          ("② 보호본",      lambda i: f"{R}/out/{CELL}/{i}.png",        (230,140,30)),
          ("③ 타깃",        lambda i: f"{TP}/{tg[i]}",                  (90,90,100)),
          ("④ 원본 합성",   lambda i: f"{CLEAN}/{m}/clean/{i}.png",     (60,110,200)),
          ("⑤ 보호본 합성", lambda i: f"{R}/swaps/{m}/{CELL}/{i}.png",  (200,70,60))]
    W=len(COLS)*(C+PAD)+PAD; H=HDR+len(ids)*(C+PAD+LAB)+12
    cv_=Image.new("RGB",(W,H),(248,248,250)); d=ImageDraw.Draw(cv_)
    nm={"qwen2511":"Qwen-Image-Edit 2511","klein9b":"Klein 9B"}.get(m,m)
    d.text((PAD+2,12),f"{nm} — 어텐션 교란 {CELL} · 전체 체인",font=fb,fill=(15,15,20))
    d.text((PAD+2,44),"① 원본 → ② 보호본(노이즈) → ③ 타깃과 합성 → ⑤.  ④는 보호 없이 합성한 것.  ④↔⑤ 를 비교한다.",
           font=fs,fill=(90,90,98))
    for r,i in enumerate(ids):
        y=HDR+r*(C+PAD+LAB)
        for c,(n,fn,col) in enumerate(COLS):
            x=PAD+c*(C+PAD); p=fn(i); im=cv2.imread(p) if os.path.exists(p) else None
            if im is None:
                d.rectangle([x,y,x+C,y+C],fill=(228,228,232)); d.text((x+8,y+C//2),"없음",font=fr,fill=(130,130,135))
            else:
                cv_.paste(Image.fromarray(cv2.resize(im,(C,C),interpolation=cv2.INTER_AREA)[:,:,::-1]),(x,y))
            d.rectangle([x-1,y-1,x+C,y+C],outline=col,width=3)
            d.text((x+2,y+C+4),n,font=fr,fill=(30,30,35))
        jp=f"{R}/out/{CELL}/{i}.json"
        if os.path.exists(jp):
            J=json.load(open(jp))
            d.text((PAD+2+(C+PAD),y+C+23),f"A {J['A']:.4f} · L∞ {J['Linf']:.0f} · PSNR {J['PSNR']:.1f}",
                   font=fs,fill=(150,60,50))
        d.text((PAD+2,y+C+23),i,font=fs,fill=(120,120,128))
    p=f"{R}/grids/{CELL}_{m}.png"; os.makedirs(os.path.dirname(p),exist_ok=True)
    cv_.save(p); made.append(p); print(p)
