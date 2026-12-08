import os,sys,json,functools,torch
R='/data2/deepfake/DeepFake_Prevention/Prevention/pdbench'; os.chdir(R)
for p in ['/data2/deepfake/DeepFake_Prevention/Prevention/DF_RAP',R+'/disrupting_methods',R]: sys.path.insert(0,p)
os.environ.setdefault('CUDA_VISIBLE_DEVICES', os.environ.get('GPU','0'))
_o=torch.load; torch.load=functools.partial(_o, weights_only=False)
from utils.utils import load_wrapper, load_image
from df_rap.df_rap import df_rap_attack
from torchvision.utils import save_image
DS=os.environ['DATASET']; HERE=R+'/faceshield_bench'
L=json.load(open(f'{HERE}/bench_lists.json'))[DS]; SRC,TGT=L['source'],L['target']; N=len(SRC)
d=torch.load('/data2/deepfake/DeepFake_Prevention/Prevention/DF_RAP/checkpoints/ComGAN/ComG_model.pt',map_location='cuda')
ComG=d['ComG'].cuda().eval(); ComG_woj=d['ComG_woj'].cuda().eval()
OUT=f'{HERE}/out/{DS}/df_rap'; os.makedirs(f'{OUT}/protected',exist_ok=True); os.makedirs(f'{OUT}/swap',exist_ok=True)
wrap,cfg=load_wrapper('simswap',device='cuda')
for i in range(N):
    sid=f'{i:03d}'
    if os.path.exists(f'{OUT}/swap/{sid}.png'): continue
    x,_=load_image(SRC[i],'cuda'); t,_=load_image(TGT[i],'cuda')
    try:
        try: wrap.set_target(t)
        except: pass
        adv=df_rap_attack(wrap,x,epsilon=0.05,alpha=0.01,steps=30,ref=t,ComG=ComG)
        adv=(adv[0] if isinstance(adv,(tuple,list)) else adv).detach()
        try: wrap.set_target(t)
        except: pass
        with torch.no_grad(): sw=wrap(adv,ref=t)
        save_image((adv+1)/2,f'{OUT}/protected/{sid}.png'); save_image((sw+1)/2,f'{OUT}/swap/{sid}.png')
    except Exception as e:
        print(f'!! pair{sid} FAIL {repr(e)[:140]}',flush=True)
    if (i+1)%20==0: print(f'{DS} {i+1}/{N}',flush=True)
print(f'DFRAP_DONE {DS}',flush=True)
