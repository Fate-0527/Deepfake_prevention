# -*- coding: utf-8 -*-
"""1024 tau 격자 요약 + 육안 그리드.  사용: grid_report.py <출력디렉터리>"""
import os, sys, json, glob, csv
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

E="/data2/deepfake/exp256"
SRC="/data2/deepfake/face_swap_dataset/source_celeba"
SW=f"{E}/runs/tau_grid_1024/swaps"
OUT=sys.argv[1]; os.makedirs(OUT,exist_ok=True)
IDS=[l.strip() for l in open(f"{E}/runs/tau_grid_1024/ids_main.txt") if l.strip()]
TAUV=[0.65,0.50,0.35,0.20]; TAUI=[0.65,0.40,0.15]
CELLS={}
for t,p,tv,ti in (("V065","tau_vae_1024",0.65,0.65),("V050","tau_vae_1024",0.50,0.65),
                  ("V035","tau_vae_1024",0.35,0.65),("V020","tau_vae_1024",0.20,0.65),
                  ("H_V65I15","tau_id_1024",0.65,0.15),("J_V20I15","tau_id_1024",0.20,0.15),
                  ("G_V65I40","tau_grid_1024",0.65,0.40),("G_V20I40","tau_grid_1024",0.20,0.40),
                  ("G_V35I15","tau_grid_1024",0.35,0.15),("G_V50I15","tau_grid_1024",0.50,0.15),
                  ("G_V35I40","tau_grid_1024",0.35,0.40),("G_V50I40","tau_grid_1024",0.50,0.40)):
    CELLS[(tv,ti)]=(t,f"{E}/runs/{p}/out/main/{t}")

# ── 인코더 ───────────────────────────────────────────────────────────
from insightface.app import FaceAnalysis
IR="/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap"
app=FaceAnalysis(name="antelopev2",root=IR,providers=["CPUExecutionProvider"],
                 allowed_modules=["detection","recognition"])
app.prepare(ctx_id=-1,det_size=(320,320)); app.det_model.det_thresh=0.05
_c={}
def emb(p):
    if p in _c: return _c[p]
    v=None; im=cv2.imread(p) if os.path.exists(p) else None
    if im is not None:
        f=app.get(im)
        if f:
            b=max(f,key=lambda x:(x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
            v=b.embedding/np.linalg.norm(b.embedding)
    _c[p]=v; return v

L=[]
def say(s=""): L.append(s); print(s,flush=True)

say("1024 tau 격자 — 보호본 합성이 원본 합성과 육안으로 다른가")
say("="*78); say()

# ── 1. 진행 현황 ─────────────────────────────────────────────────────
say("[1] 칸별 진행")
say(f"{'':12s}" + "".join(f"τ_id {t:<8.2f}" for t in TAUI))
for tv in TAUV:
    row=f"τ_vae {tv:<6.2f}"
    for ti in TAUI:
        tag,d=CELLS[(tv,ti)]
        n=len(glob.glob(f"{d}/*.png"))
        row+=f"{tag.split('_')[-1] if '_' in tag else tag:>6s} {n}/4  "
    say(row)
say()

# ── 2. 공격 지표 ─────────────────────────────────────────────────────
say("[2] 공격 지표 (칸 평균, n=완료 장수)")
say(f"{'칸':10s} {'τ_vae':>6s} {'τ_id':>5s} {'n':>2s} {'PSNR':>6s} {'L2':>6s} {'L∞':>5s} "
    f"{'s_vae':>6s} {'s_id':>6s} {'viol>0':>6s} {'rounds':>6s}")
for ti in TAUI:
    for tv in TAUV:
        tag,d=CELLS[(tv,ti)]
        fs=sorted(glob.glob(f"{d}/*.json"))
        if not fs: continue
        D=[json.load(open(f)) for f in fs]
        g=lambda k: float(np.mean([x[k] for x in D]))
        nv=sum(1 for x in D if x.get("viol",0)>1e-6)
        say(f"{tag:10s} {tv:6.2f} {ti:5.2f} {len(D):2d} {g('PSNR'):6.2f} {g('L2'):6.2f} "
            f"{g('Linf'):5.1f} {g('s_vae'):6.3f} {g('s_id'):6.3f} {nv:6d} {g('rounds_run'):6.1f}")
say()

# ── 3. 원본합성 기준선 유효성 ────────────────────────────────────────
say("[3] 원본 합성 기준선 (cos(소스, 원본합성). FAR=0.1% 임계 0.238 미만이면 판정 제외)")
valid={}
for m in ("qwen2511","klein9b"):
    say(f"  {m}")
    for i in IDS:
        s=emb(f"{SRC}/{i}.png"); c=emb(f"{SW}/{m}/clean/{i}.png")
        v=float(c@s) if (s is not None and c is not None) else float("nan")
        valid[(m,i)] = (v==v and v>=0.238)
        say(f"    {i}  {v:6.3f}  {'유효' if valid[(m,i)] else '제외'}")
say()

# ── 4. ISM / CIDR ────────────────────────────────────────────────────
say("[4] ISM = cos(소스, 보호본합성) · CIDR = 1 − (1−ISM_clean)/(1−ISM_prot)")
say("    유효 이미지만 사용. 낮은 ISM = 방어 성공")
for m in ("qwen2511","klein9b"):
    use=[i for i in IDS if valid.get((m,i))]
    if not use: say(f"  {m}: 유효 이미지 없음"); continue
    cl=[float(emb(f"{SW}/{m}/clean/{i}.png")@emb(f"{SRC}/{i}.png")) for i in use]
    base=float(np.mean(cl))
    say(f"  {m}  clean ISM {base:.4f}  (유효 {len(use)}/{len(IDS)}장)")
    say(f"    {'칸':10s} {'τ_vae':>6s} {'τ_id':>5s} {'n':>2s} {'ISM↓':>7s} {'CIDR↑':>7s}")
    for ti in TAUI:
        for tv in TAUV:
            tag,_=CELLS[(tv,ti)]
            vals=[]
            for i in use:
                a=emb(f"{SW}/{m}/{tag}/{i}.png"); s=emb(f"{SRC}/{i}.png")
                if a is not None and s is not None: vals.append(float(a@s))
            if not vals: continue
            ip=float(np.mean(vals))
            cidr=max(0.0,1-(1-base)/(1-ip)) if ip<1 else 0.0
            say(f"    {tag:10s} {tv:6.2f} {ti:5.2f} {len(vals):2d} {ip:7.4f} {cidr:7.3f}")
say()

# ── 5. 육안 그리드 ───────────────────────────────────────────────────
FB="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FR="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
fb=ImageFont.truetype(FB,24,index=1); fr=ImageFont.truetype(FR,17,index=1)
fs=ImageFont.truetype(FR,14,index=1)
made=[]
for m in ("qwen2511","klein9b"):
    for i in IDS:
        C=250; PAD=5; LAB=26; HDR=86; ROWLAB=74
        LEFT=ROWLAB+C+PAD+18            # 행이름 + 원본합성 1열
        W=LEFT+len(TAUI)*(C+PAD)+PAD
        H=HDR+len(TAUV)*(C+PAD+LAB)+16
        cv=Image.new("RGB",(W,H),(248,248,250)); d=ImageDraw.Draw(cv)
        nm={"qwen2511":"Qwen-Image-Edit 2511","klein9b":"Klein 9B"}[m]
        ok=valid.get((m,i))
        d.text((PAD+2,12),f"{nm} · {i}  —  1024 τ 격자",font=fb,fill=(15,15,20))
        d.text((PAD+2,44),("맨 왼쪽이 원본 합성(파랑). 나머지는 보호본 합성(빨강)."
                           if ok else "주의: 이 이미지는 원본 합성이 소스를 못 담았다 — 판정에서 제외"),
               font=fr,fill=(70,70,78) if ok else (200,60,50))
        # 원본합성 1열
        y0=HDR; xc=ROWLAB
        d.text((xc+4,HDR-22),"원본 합성",font=fr,fill=(30,30,35))
        p=f"{SW}/{m}/clean/{i}.png"; im=cv2.imread(p)
        if im is not None:
            cv.paste(Image.fromarray(cv2.resize(im,(C,C),interpolation=cv2.INTER_AREA)[:,:,::-1]),(xc,y0))
            d.rectangle([xc-1,y0-1,xc+C,y0+C],outline=(60,110,200),width=3)
            d.text((xc+2,y0+C+4),"clean (모든 행 공통)",font=fs,fill=(80,80,86))
        else:
            d.rectangle([xc,y0,xc+C,y0+C],fill=(228,228,232))
        for c,ti in enumerate(TAUI):
            d.text((LEFT+c*(C+PAD)+4,HDR-22),f"τ_id {ti:.2f}",font=fr,fill=(30,30,35))
        for r,tv in enumerate(TAUV):
            y=HDR+r*(C+PAD+LAB)
            d.text((4,y+C//2-18),f"τ_vae\n{tv:.2f}",font=fr,fill=(30,30,35))
            for c,ti in enumerate(TAUI):
                x=LEFT+c*(C+PAD); tag,_=CELLS[(tv,ti)]
                im=cv2.imread(f"{SW}/{m}/{tag}/{i}.png")
                if im is None:
                    d.rectangle([x,y,x+C,y+C],fill=(228,228,232))
                    d.text((x+C//2-24,y+C//2),"미완",font=fr,fill=(130,130,135))
                else:
                    cv.paste(Image.fromarray(cv2.resize(im,(C,C),interpolation=cv2.INTER_AREA)[:,:,::-1]),(x,y))
                    d.rectangle([x-1,y-1,x+C,y+C],outline=(200,70,60),width=3)
                jf=f"{CELLS[(tv,ti)][1]}/{i}.json"
                if os.path.exists(jf):
                    J=json.load(open(jf))
                    d.text((x+2,y+C+4),f"PSNR {J['PSNR']:.1f} · L∞ {J['Linf']:.0f}",font=fs,fill=(80,80,86))
        p=f"{OUT}/grid_{m}_{i}.png"; cv.save(p); made.append(p)
say(f"[5] 육안 그리드 {len(made)}장 생성")
for p in made: say(f"    {p}")

open(f"{OUT}/summary.txt","w").write("\n".join(L))
print(f"\n-> {OUT}/summary.txt")
