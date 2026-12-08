# -*- coding: utf-8 -*-
"""tau_deep_256 육안 판정 그리드.
 (A) chain_<model>_<cond>.png : 5행(이미지) x 5열 [①소스 ②보호본 ③타깃 ④원본합성 ⑤보호본합성]
 (B) cmp_<model>.png          : 5행(이미지) x 9열 [소스, 타깃, 원본합성, 7칸 보호본합성]
"""
import os, csv
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

E="/data2/deepfake/exp256"; R=f"{E}/runs/tau_deep_256"; G=f"{R}/grids"
os.makedirs(G, exist_ok=True)
S=256; PAD=6; LBL=26; HDR=30
CONDS=[("T065","tau 0.65/0.65","eot"),("A_V50","A 0.50/0.65","td"),("B_V35","B 0.35/0.65","td"),
       ("C_V20","C 0.20/0.65","td"),("D_I35","D 0.65/0.35","td"),("E_V35I35","E 0.35/0.35","td"),
       ("F_V20I20","F 0.20/0.20","td")]
MODELS=["qwen2511","klein9b"]
IDS=[l.strip() for l in open(f"{R}/ids_main.txt") if l.strip()]
tgt={r[0]:r[2] for r in list(csv.reader(open(f"{E}/csv/clean_celeba.csv")))[1:]}
for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
          "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
    if os.path.exists(p): FP=p; break
else: FP=None
F1=ImageFont.truetype(FP,17) if FP else ImageFont.load_default()
F2=ImageFont.truetype(FP,13) if FP else ImageFont.load_default()

def tile(p):
    im=cv2.imread(p) if p and os.path.exists(p) else None
    if im is None: return Image.new("RGB",(S,S),(40,40,40))
    if im.shape[0]!=S or im.shape[1]!=S: im=cv2.resize(im,(S,S),interpolation=cv2.INTER_AREA)
    return Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))

def prot(cond,kind,i):
    return (f"{E}/runs/eot_ablate/out/main/B_k4m25/{i}.png" if kind=="eot"
            else f"{R}/out/main/{cond}/{i}.png")

def compose(cols_hdr, rows, out, title):
    nc=len(cols_hdr); nr=len(rows)
    W=PAD+nc*(S+PAD); H=HDR+PAD+LBL+nr*(S+PAD+LBL)
    cv=Image.new("RGB",(W,H),(18,18,18)); d=ImageDraw.Draw(cv)
    d.text((PAD,6),title,font=F1,fill=(255,235,120))
    y=HDR+PAD
    for c,h in enumerate(cols_hdr):
        d.text((PAD+c*(S+PAD)+3,y+4),h,font=F2,fill=(170,220,255))
    y+=LBL
    for lab,paths in rows:
        for c,p in enumerate(paths):
            cv.paste(tile(p),(PAD+c*(S+PAD),y))
        d.text((PAD+3,y+S+3),lab,font=F2,fill=(210,210,210))
        y+=S+PAD+LBL
    cv.save(out); print(out)

for m in MODELS:
    # (A) 조건별 5열 체인
    for cond,lab,kind in CONDS:
        rows=[(i.replace("img000000",""),
               [f"{E}/src256/celeba/{i}.png", prot(cond,kind,i), tgt[i],
                f"{R}/swaps/{m}/{i}__clean.png", f"{R}/swaps/{m}/{i}__{cond}.png"]) for i in IDS]
        compose(["(1) source","(2) protected","(3) target","(4) clean swap","(5) protected swap"],
                rows, f"{G}/chain_{m}_{cond}.png", f"{m}  |  {lab}  |  256")
    # (B) 전 조건 출력 비교
    hdr=["source","target","clean swap"]+[l for _,l,_ in CONDS]
    rows=[(i.replace("img000000",""),
           [f"{E}/src256/celeba/{i}.png", tgt[i], f"{R}/swaps/{m}/{i}__clean.png"]
          +[f"{R}/swaps/{m}/{i}__{c}.png" for c,_,_ in CONDS]) for i in IDS]
    compose(hdr, rows, f"{G}/cmp_{m}.png", f"{m}  |  swap output across tau cells  |  256")
    # (C) 보호본(소스) 비가시성 비교
    hdr=["source"]+[l for _,l,_ in CONDS]
    rows=[(i.replace("img000000",""),
           [f"{E}/src256/celeba/{i}.png"]+[prot(c,k,i) for c,_,k in CONDS]) for i in IDS]
    compose(hdr, rows, f"{G}/prot_sources.png", "protected sources across tau cells  |  256")
    break_=None
