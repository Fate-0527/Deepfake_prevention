# -*- coding: utf-8 -*-
"""FaceShield-protocol baseline run: 100 source-target PAIRS per dataset, SimSwap generator.
Defenses (pdbench unified impls): PGD, Disrupting-Deepfake, Anti-Forgery, LEAT  + clean baseline.
Each source is protected (attack perturbs the SOURCE), then swapped onto its paired target.
env: DATASET=celebahq|vggface2hq   GPU=0|1
Resumable (skips existing). Out: faceshield_bench/out/<ds>/<method>/{protected,swap}/<idx>.png
"""
import os, sys, json, time, functools, torch
R='/data2/deepfake/DeepFake_Prevention/Prevention/pdbench'
os.chdir(R); sys.path.insert(0,R); sys.path.insert(0,R+'/disrupting_methods')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', os.environ.get('GPU','0'))
_o=torch.load; torch.load=functools.partial(_o, weights_only=False)   # pickled arcface .tar needs this on torch>=2.6
from utils.utils import load_wrapper, load_image, run_pgd_attack, run_anti_attack, run_disrupting_attack
from disrupting_methods.LEAT.leat import lpgd_attack
from torchvision.utils import save_image

DS=os.environ.get('DATASET','celebahq'); dev='cuda'
HERE=os.path.dirname(os.path.abspath(__file__))
L=json.load(open(f'{HERE}/bench_lists.json'))[DS]
SRC,TGT=L['source'],L['target']; N=len(SRC)
OUT=f'{HERE}/out/{DS}'
print(f'[{DS}] {N} pairs  GPU={os.environ.get("CUDA_VISIBLE_DEVICES")}', flush=True)

wrap,cfg = load_wrapper('simswap', device=dev)

METHODS = {
 'pgd':        lambda x,t: run_pgd_attack(wrap, x, target_tensor=t, config=cfg, epsilon=0.05, alpha=0.01, steps=30),
 'leat':       lambda x,t: lpgd_attack(wrap, x, epsilon=0.05, alpha=0.01, steps=30, ref=t),
 'disrupting': lambda x,t: run_disrupting_attack(wrap, x, target_tensor=t, config=cfg, epsilon=0.05, alpha=0.01, steps=30),
 'anti':       lambda x,t: run_anti_attack(wrap, x, target_tensor=t, config=cfg, epsilon=0.05, lr=1e-4, steps=200),
}
for m in METHODS: os.makedirs(f'{OUT}/{m}/protected', exist_ok=True); os.makedirs(f'{OUT}/{m}/swap', exist_ok=True)
os.makedirs(f'{OUT}/clean/swap', exist_ok=True)

t0=time.time()
for i in range(N):
    sid=f'{i:03d}'
    x,_ = load_image(SRC[i], dev); t,_ = load_image(TGT[i], dev)
    try: wrap.set_target(t)
    except Exception: pass
    cp=f'{OUT}/clean/swap/{sid}.png'
    if not os.path.exists(cp):
        with torch.no_grad(): save_image((wrap(x, ref=t)+1)/2, cp)
    for m,fn in METHODS.items():
        pp=f'{OUT}/{m}/protected/{sid}.png'; sp=f'{OUT}/{m}/swap/{sid}.png'
        if os.path.exists(pp) and os.path.exists(sp): continue
        try:
            adv = fn(x,t); adv = (adv[0] if isinstance(adv,(tuple,list)) else adv).detach()
            with torch.no_grad(): sw = wrap(adv, ref=t)
            save_image((adv+1)/2, pp); save_image((sw+1)/2, sp)
        except Exception as e:
            print(f'  !! {m} pair{sid} FAILED: {repr(e)[:120]}', flush=True)
    if (i+1)%10==0:
        el=time.time()-t0
        print(f'  {i+1}/{N}  {el/60:.1f}min  eta ~{el/(i+1)*(N-i-1)/60:.0f}min', flush=True)
print(f'FS_BASELINES_DONE {DS} {N} pairs {(time.time()-t0)/60:.1f}min', flush=True)
