# read-only: cos(src, clean swap) for GAN/Diff models not in paper_cidr_256_perimage.csv (CPU only)
import os, sys, csv, numpy as np, cv2
E="/data2/deepfake/exp256"; PDB="/data2/deepfake/DeepFake_Prevention/Prevention/pdbench"
IR="/data2/deepfake/DeepFake_Prevention/Prevention/Instant/InstantID-faceswap"
CKPT="/data2/deepfake/DeepFake_Prevention/Prevention/REFace/Other_dependencies/arcface/model_ir_se50.pth"
OUT=sys.argv[1]
SW={"blendswap":f"{E}/runs/a1_256gan/swaps/blendswap/clean/{{i}}.png",
    "instantid":f"{E}/runs/a1_256gan/swaps/instantid/clean/{{i}}.png",
    "uniface":  f"{E}/runs/a2_256diff/swaps/uniface/clean/{{i}}.png",
    "diffswap": f"{E}/runs/a2_256diff/swaps/diffswap/clean/{{i}}.png",
    "diffface": f"{E}/runs/a2_256diff/swaps/diffface/clean/{{i}}.png"}
import torch; _tl=torch.load; torch.load=lambda *a,**k: _tl(*a,**{**k,"map_location":"cpu"})
sys.path.insert(0,PDB)
from evaluation import evaluate_id as EI
from evaluation.face_idloss import IDLoss
assert str(EI.DEVICE)=="cpu", EI.DEVICE
EI.arcface=IDLoss(CKPT).to(EI.DEVICE).eval()
from insightface.app import FaceAnalysis
app=FaceAnalysis(name="antelopev2",root=IR,providers=["CPUExecutionProvider"],allowed_modules=["detection","recognition"])
app.prepare(ctx_id=-1,det_size=(320,320)); app.det_model.det_thresh=0.05
def arc(p):
    f=app.get(cv2.imread(p))
    if not f: return None
    b=max(f,key=lambda x:(x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1])); return b.embedding/np.linalg.norm(b.embedding)
ids=[r[0] for r in list(csv.reader(open(f"{E}/csv/clean_celeba.csv")))[1:]]
w=csv.writer(open(OUT,"w")); w.writerow(["model","id","irse_cos","arc_cos"])
for i in ids:
    sp=f"{E}/src256/celeba/{i}.png"; st=EI.load_image_as_tensor(sp); sa=arc(sp)
    for m,t in SW.items():
        p=t.format(i=i)
        if not os.path.exists(p): w.writerow([m,i,"",""]); continue
        L=EI.compute_id_loss(st,EI.load_image_as_tensor(p)); a=arc(p)
        w.writerow([m,i,1-L, float(sa@a) if (sa is not None and a is not None) else ""])
print("done",len(ids))
