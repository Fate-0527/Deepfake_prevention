# -*- coding: utf-8 -*-
"""tau_id_070 채점 + 육안 그리드 — 8조건 x 1장 x DiT 4모델."""
import os, json
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from insightface.app import FaceAnalysis

E="/data2/deepfake/exp256"; R=f"{E}/runs/tau_id_070"; G=f"{R}/grids"
IR="/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap"
TH=0.238; ID="img00000002"; TGT=f"{E}/tgt256/celeba/img00029997.png"
CONDS=[("V065_I065","0.65/0.65 (대조)"),("V070_I070","0.70/0.70"),("V070_I050","0.70/0.50"),
       ("V070_I035","0.70/0.35"),("V070_I020","0.70/0.20"),("V070_I000","0.70/0.00"),
       ("V070_Im020","0.70/-0.20")]
MODELS=["qwen2509","qwen2511","klein4b","klein9b"]
os.makedirs(G,exist_ok=True)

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
def cos(a,b): return None if (a is None or b is None) else float(a@b)
def psnr(p,q):
    A=cv2.imread(p); B=cv2.imread(q)
    if A is None or B is None: return None
    if A.shape!=B.shape: B=cv2.resize(B,(A.shape[1],A.shape[0]),cv2.INTER_AREA)
    m=((A.astype(float)-B.astype(float))**2).mean()
    return 99.0 if m<=1e-12 else float(10*np.log10(255.0**2/m))
def fmt(v,f="{:.3f}"): return "–" if v is None else f.format(v)

SRC=f"{E}/src256/celeba/{ID}.png"
sw=lambda m,c: f"{R}/swaps/{m}/{ID}__{c}.png"
prot=lambda c: f"{R}/out/main/{c}/{ID}.png"

# 공격측
atk={}
for c,_ in CONDS:
    p=f"{R}/out/main/{c}/{ID}.json"
    atk[c]=json.load(open(p)) if os.path.exists(p) else {}

L=[f"# tau_id_070 — τ_vae 0.70 고정 × τ_id 사다리 (1장 {ID}, DiT 4모델)\n",
   f"- 실효 시드 전 칸 동일(인덱스 0, --seed 7730). 유효성 기준 clean ISM ≥ {TH}\n",
   "\n## 공격측 (보호본)\n",
   "| 칸 | s_vae | s_id | L∞ | L2 | 보호본 PSNR | c |","|---|---|---|---|---|---|---|"]
for c,lab in CONDS:
    j=atk[c]
    L.append(f"| {lab} | {fmt(j.get('s_vae'))} | {fmt(j.get('s_id'))} | {fmt(j.get('Linf'),'{:.0f}')} | "
             f"{fmt(j.get('L2'),'{:.2f}')} | {fmt(j.get('PSNR'),'{:.2f}')} | {fmt(j.get('c'),'{:.1f}')} |")

res={}
for m in MODELS:
    ic=cos(emb(SRC),emb(sw(m,"clean")))
    L.append(f"\n\n## {m}   clean ISM {fmt(ic,'{:.4f}')}"
             +("" if (ic is not None and ic>=TH) else "   **무효 — 원본합성이 소스 신원을 담지 않음**")+"\n")
    L.append("| 칸 | ①출력cos↓ | ①출력PSNR↓ | ②ISM↓ | ③인식 | CIDR↑ |")
    L.append("|---|---|---|---|---|---|")
    for c,lab in CONDS:
        ip=cos(emb(SRC),emb(sw(m,c))); oc=cos(emb(sw(m,"clean")),emb(sw(m,c)))
        op=psnr(sw(m,"clean"),sw(m,c))
        cidr=(max(0.0,1-(1-ic)/(1-ip)) if (ic is not None and ip is not None) else None)
        res[(m,c)]=dict(ism_c=ic,ism_p=ip,out_cos=oc,out_psnr=op,cidr=cidr)
        rec="–" if ip is None else ("O" if ip>=TH else "X")
        L.append(f"| {lab} | {fmt(oc)} | {fmt(op,'{:.2f}')} | {fmt(ip,'{:.4f}')} | {rec} | {fmt(cidr)} |")
open(f"{R}/RESULT.md","w").write("\n".join(L)+"\n")
json.dump({f"{k[0]}|{k[1]}":v for k,v in res.items()},open(f"{R}/RESULT.json","w"),
          ensure_ascii=False,indent=1)
print("\n".join(L))

# ---- 그리드 ----
S=256; PAD=6; LBL=26; HDR=30
for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
          "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
    if os.path.exists(p): FP=p; break
else: FP=None
F1=ImageFont.truetype(FP,17) if FP else ImageFont.load_default()
F2=ImageFont.truetype(FP,13) if FP else ImageFont.load_default()
def tile(p):
    im=cv2.imread(p) if p and os.path.exists(p) else None
    if im is None: return Image.new("RGB",(S,S),(40,40,40))
    if im.shape[:2]!=(S,S): im=cv2.resize(im,(S,S),interpolation=cv2.INTER_AREA)
    return Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
def compose(hdr,rows,out,title):
    nc,nr=len(hdr),len(rows)
    W=PAD+nc*(S+PAD); H=HDR+PAD+LBL+nr*(S+PAD+LBL)
    cv_=Image.new("RGB",(W,H),(18,18,18)); d=ImageDraw.Draw(cv_)
    d.text((PAD,6),title,font=F1,fill=(255,235,120)); y=HDR+PAD
    for i,h in enumerate(hdr): d.text((PAD+i*(S+PAD)+3,y+4),h,font=F2,fill=(170,220,255))
    y+=LBL
    for lab,ps in rows:
        for i,p in enumerate(ps): cv_.paste(tile(p),(PAD+i*(S+PAD),y))
        d.text((PAD+3,y+S+3),lab,font=F2,fill=(210,210,210)); y+=S+PAD+LBL
    cv_.save(out); print(out)

# (A) 모델별: 행=칸, 열=①소스 ②보호본 ③타깃 ④원본합성 ⑤보호본합성
for m in MODELS:
    rows=[(lab,[SRC,prot(c),TGT,sw(m,"clean"),sw(m,c)]) for c,lab in CONDS]
    compose(["(1) source","(2) protected","(3) target","(4) clean swap","(5) protected swap"],
            rows,f"{G}/chain_{m}.png",f"{m}  |  tau_vae 0.70 fixed, tau_id ladder  |  {ID}")
# (B) 행=모델, 열=clean + 7칸 출력
rows=[(m,[sw(m,"clean")]+[sw(m,c) for c,_ in CONDS]) for m in MODELS]
compose(["clean swap"]+[l for _,l in CONDS],rows,f"{G}/cmp_models.png",
        f"swap output | rows = DiT models, cols = tau_id ladder | {ID}")
# (C) 보호본 비가시성
rows=[("protected sources",[SRC]+[prot(c) for c,_ in CONDS])]
compose(["source"]+[l for _,l in CONDS],rows,f"{G}/prot_sources.png",
        f"protected source invisibility | tau_vae 0.70 fixed | {ID}")
