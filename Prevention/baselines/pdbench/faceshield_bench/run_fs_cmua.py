import os,sys,json,functools,torch
R='/data2/deepfake/DeepFake_Prevention/Prevention/pdbench'; os.chdir(R); sys.path.insert(0,R)
os.environ.setdefault('CUDA_VISIBLE_DEVICES', os.environ.get('GPU','0'))
_o=torch.load; torch.load=functools.partial(_o, weights_only=False)
from utils.utils import load_wrapper, load_image
from torchvision.utils import save_image
DS=os.environ['DATASET']; HERE=R+'/faceshield_bench'
L=json.load(open(f'{HERE}/bench_lists.json'))[DS]; SRC,TGT=L['source'],L['target']
PERT='/data2/deepfake/DeepFake_Prevention/Prevention/CMUA/unpacked/CMUA/perturbation.pt'
p=torch.load(PERT,map_location='cpu'); p=p if torch.is_tensor(p) else list(p.values())[0]
p=p.cuda().float();  p=p.unsqueeze(0) if p.dim()==3 else p
OUT=f'{HERE}/out/{DS}/cmua'; os.makedirs(f'{OUT}/protected',exist_ok=True); os.makedirs(f'{OUT}/swap',exist_ok=True)
wrap,cfg=load_wrapper('simswap',device='cuda')
import torch.nn.functional as F
for i in range(len(SRC)):
    sid=f'{i:03d}'; 
    if os.path.exists(f'{OUT}/swap/{sid}.png'): continue
    x,_=load_image(SRC[i],'cuda'); t,_=load_image(TGT[i],'cuda')
    pp=p if p.shape[-1]==x.shape[-1] else F.interpolate(p,size=x.shape[-2:],mode='bilinear')
    adv=(x+pp).clamp(-1,1)
    try: wrap.set_target(t)
    except: pass
    with torch.no_grad(): sw=wrap(adv,ref=t)
    save_image((adv+1)/2,f'{OUT}/protected/{sid}.png'); save_image((sw+1)/2,f'{OUT}/swap/{sid}.png')
print(f'CMUA_DONE {DS}',flush=True)
