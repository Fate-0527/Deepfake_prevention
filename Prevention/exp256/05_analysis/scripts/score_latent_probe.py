# -*- coding: utf-8 -*-
"""[1차 선별] 잠재 상한 실험 채점.

ISM  = cos(원본 소스 1024, 합성 결과)
CIDR = 1 - ISM_cond / ISM_clean     (분모는 같은 이미지의 clean 합성)
인코더 3종: ArcFace(antelopev2) · IR-SE50 · FaceNet(VGGFace2)  — 계열이 다른 셋
사용: score_latent_probe.py <모델[,모델]> [--no-facenet]
"""
import os, sys, csv, json, warnings, statistics as st
warnings.filterwarnings("ignore")
import numpy as np, cv2, torch

E = "/data2/deepfake/exp256"; P = "/data2/deepfake/DeepFake_Prevention/Prevention"
R = f"{E}/runs/latent_probe20"; SRC1024 = "/data2/deepfake/face_swap_dataset/source_celeba"
MODELS = sys.argv[1].split(","); USE_FN = "--no-facenet" not in sys.argv

_app=_irse=_fn=None
def _arc(p):
    global _app
    if _app is None:
        from insightface.app import FaceAnalysis
        _app=FaceAnalysis(name="antelopev2",root=f"{P}/Instant/InstantID-faceswap",
                          providers=["CPUExecutionProvider"],allowed_modules=["detection","recognition"])
        _app.prepare(ctx_id=-1,det_size=(320,320)); _app.det_model.det_thresh=0.05
    im=cv2.imread(p); fs=_app.get(im) if im is not None else []
    if not fs: return None
    b=max(fs,key=lambda x:(x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
    return b.embedding/np.linalg.norm(b.embedding)
def _irse_e(p):
    global _irse
    if _irse is None:
        sys.path.insert(0,f"{P}/REFace")
        from src.Face_models.encoders.model_irse import Backbone
        _irse=Backbone(input_size=112,num_layers=50,drop_ratio=0.6,mode="ir_se")
        _irse.load_state_dict(torch.load(f"{P}/REFace/Other_dependencies/arcface/model_ir_se50.pth",map_location="cpu"))
        _irse.eval()
    im=cv2.imread(p)
    if im is None: return None
    x=cv2.resize(im,(256,256))[:,:,::-1][35:223,32:220]
    x=cv2.resize(x,(112,112)).astype(np.float32)/255.
    with torch.no_grad():
        v=_irse((torch.from_numpy(x.transpose(2,0,1).copy())[None]-0.5)/0.5)[0][0].numpy()
    return v/np.linalg.norm(v)
def _facenet(p):
    global _fn
    if _fn is None:
        from facenet_pytorch import MTCNN, InceptionResnetV1
        d="cuda" if torch.cuda.is_available() else "cpu"
        _fn=(MTCNN(image_size=160,margin=0,device=d,selection_method="largest"),
             InceptionResnetV1(pretrained="vggface2").eval().to(d),d)
    mt,net,d=_fn
    im=cv2.imread(p)
    if im is None: return None
    with torch.no_grad():
        f=mt(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
        if f is None: return None
        v=net(f.unsqueeze(0).to(d))[0]
    return (v/v.norm()).cpu().numpy()
ENCS=[("ArcFace",_arc),("IR-SE50",_irse_e)]+([("FaceNet",_facenet)] if USE_FN else [])
_c={}
def emb(n,fn,p):
    k=(n,p)
    if k not in _c: _c[k]=fn(p) if os.path.exists(p) else None
    return _c[k]

ids=[l.strip() for l in open(f"{R}/ids20.txt") if l.strip()]
CONDS=["clean"]+[f"{d}{int(t*100):03d}" for d in ("rand","ident") for t in (0.65,0.50,0.35,0.20)]
rt={}
if os.path.exists(f"{R}/src/probe.json"):
    for r in json.load(open(f"{R}/src/probe.json")):
        rt.setdefault(f"{r['dir']}{int(round(r['tau_target']*100)):03d}",[]).append(r["cos_roundtrip"])

MD=[]
def out(s=""): print(s,flush=True); MD.append(s)
out(f"# 잠재 상한 실험 — 이미지 {len(ids)}장 · 모델 {MODELS}\n")
out("ISM = cos(원본 소스 1024, 합성 결과).  CIDR = 1 − ISM_cond/ISM_clean (이미지별 분모).")
out("CIDR 은 이미지별로 구한 뒤 중앙값을 낸다(비율이라 평균은 분모 작은 셀에 끌려간다).\n")

rows_csv=[]
for m in MODELS:
    out(f"## {m}\n```")
    hdr=f"{'조건':10s}{'왕복cos':>9s}{'n':>4s}"
    for en,_ in ENCS: hdr+=f"{en+' ISM':>14s}{'CIDR':>8s}"
    out(hdr)
    for c in CONDS:
        per={en:[] for en,_ in ENCS}; n=0
        for i in ids:
            pc=f"{R}/swaps/{m}/{i}__clean.png"; pp=f"{R}/swaps/{m}/{i}__{c}.png"
            src=f"{SRC1024}/{i}.png"
            if not (os.path.exists(pc) and os.path.exists(pp)): continue
            got=False
            for en,fn in ENCS:
                e0,ec,ep=emb(en,fn,src),emb(en,fn,pc),emb(en,fn,pp)
                if e0 is None or ec is None or ep is None: continue
                ic,ip=float(e0@ec),float(e0@ep)
                per[en].append((ip, 1-ip/ic if abs(ic)>1e-6 else float('nan')))
                got=True
            n+=got
        if n==0: continue
        rcos=st.median(rt[c]) if c in rt else float('nan')
        line=f"{c:10s}{rcos:>9.3f}{n:>4d}"
        for en,_ in ENCS:
            v=per[en]
            if not v: line+=f"{'-':>14s}{'-':>8s}"; continue
            mi=st.median([x[0] for x in v]); mc=st.median([x[1] for x in v if x[1]==x[1]])
            line+=f"{mi:>14.4f}{mc:>8.3f}"
            rows_csv.append([m,c,en,n,round(mi,4),round(mc,4),round(rcos,4) if rcos==rcos else ""])
        out(line)
    out("```\n")

os.makedirs(f"{E}/results",exist_ok=True)
with open(f"{E}/results/latent_probe20.csv","w",newline="") as f:
    w=csv.writer(f); w.writerow(["model","cond","encoder","n","ISM_med","CIDR_med","roundtrip_cos"]); w.writerows(rows_csv)
open(f"{E}/results/latent_probe20.md","w").write("\n".join(MD))
print(f"\n저장: {E}/results/latent_probe20.md  및 .csv")
