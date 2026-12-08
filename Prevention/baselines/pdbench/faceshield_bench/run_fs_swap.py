import os,sys,json,glob,functools,torch
R='/data2/deepfake/DeepFake_Prevention/Prevention/pdbench'; os.chdir(R); sys.path.insert(0,R)
os.environ.setdefault('CUDA_VISIBLE_DEVICES', os.environ.get('GPU','0'))
_o=torch.load; torch.load=functools.partial(_o, weights_only=False)
from utils.utils import load_wrapper, load_image
from torchvision.utils import save_image
DS=os.environ['DATASET']; HERE=R+'/faceshield_bench'
L=json.load(open(f'{HERE}/bench_lists.json'))[DS]; TGT=L['target']; N=len(TGT)
FSROOT=f'{HERE}/fs_raw/{DS}/total_iter30/step_size1.0/noise_clamp12'
OUT=f'{HERE}/out/{DS}/faceshield'; os.makedirs(f'{OUT}/protected',exist_ok=True); os.makedirs(f'{OUT}/swap',exist_ok=True)
wrap,cfg=load_wrapper('simswap',device='cuda')
import shutil
miss=0
for i in range(N):
    sid=f'{i:03d}'; pf=f'{FSROOT}/[{sid}]/protected.png'
    if not os.path.exists(pf): miss+=1; continue
    if os.path.exists(f'{OUT}/swap/{sid}.png'): continue
    shutil.copy(pf, f'{OUT}/protected/{sid}.png')
    adv,_=load_image(pf,'cuda'); t,_=load_image(TGT[i],'cuda')
    try: wrap.set_target(t)
    except: pass
    with torch.no_grad(): sw=wrap(adv,ref=t)
    save_image((sw+1)/2,f'{OUT}/swap/{sid}.png')
print(f'FS_SWAP_DONE {DS} miss={miss}',flush=True)
