# -*- coding: utf-8 -*-
"""가중치 스윕 방어력 평가: Qwen(VAE) / InstantID(Diffusion) 별 ISM·CIDR.
clean 기준선은 각 스와퍼의 동일 파이프라인 출력을 사용."""
import numpy as np, cv2, glob, os, json
from insightface.app import FaceAnalysis

IR = '/data2/deepfake/DeepFake_Prevention/Prevention/InstantID-faceswap'
app = FaceAnalysis(name='antelopev2', root=IR, providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640)); app.det_model.det_thresh = 0.05

def emb(p):
    im = cv2.imread(p)
    if im is None: return None
    f = app.get(im)
    if not f: return None
    return sorted(f, key=lambda x: (x['bbox'][2]-x['bbox'][0])*(x['bbox'][3]-x['bbox'][1]))[-1]['embedding']

def cos(a, b):
    return None if a is None or b is None else float(np.dot(a, b)/(np.linalg.norm(a)*np.linalg.norm(b)))

SETTINGS = [
    ('[abl] VAE only 1:0',    'sweep_v1a0'),
    ('1 : 0.25',              'sweep_v1a025'),
    ('1 : 0.5',               'sweep_v1a05'),
    ('1 : 1  (balanced)',     'prot_2term'),
    ('0.5 : 1',               'sweep_v05a1'),
    ('0.25 : 1',              'sweep_v025a1'),
    ('[abl] ArcFace only 0:1','sweep_v0a1'),
    ('A) tau_arc=-0.8 (단일백본)','asym'),
    ('B) tau_arc=-0.5 (단일백본)','asym05'),
    ('C) 백본앙상블+지터 -0.5','ens2'),
    ('C400) σ1.5 τ-0.5 S400','ens2s400'),
    ('D) σ3.0 τ-0.3','cal_s3_t03'),
    ('E) σ3.0 τ-0.5','cal_s3_t05'),
]
# (스와퍼, 스왑출력 루트, clean 기준선 디렉토리)
SWAPPERS = [
    ('Qwen(VAE)',       '/tmp/exp/sweepswap_qwen', '/tmp/exp/sweepswap_qwen/clean8'),
    ('InstantID(Diff)', '/tmp/exp/sweepswap_iid',  '/tmp/exp/swap_instantid/clean1024'),
    ('SimSwap(GAN)',     '/tmp/exp/sweepswap_simswap', '/tmp/exp/sweepswap_simswap/clean8'),
    ('Ghost(GAN)',       '/tmp/exp/sweepswap_ghost',   '/tmp/exp/sweepswap_ghost/clean8'),
]
SRC = '/tmp/exp/clean1024'   # 신원 기준 = 원본 소스

def cidr(ic, ip):
    return None if ic is None or ip is None else 1 - (1 - ic) / (1 - ip)

if __name__ == '__main__':
    from tqdm import tqdm
    # 평가 대상 ID = 파일럿 8장 (모든 스와퍼/기준선 동일 집합으로 고정)
    IDS = sorted(os.path.basename(p)[:-4] for p in glob.glob('/tmp/exp/prot_2term/*.png'))
    print('평가 ID:', len(IDS), IDS[:3], '...', flush=True)
    refs = {i: emb(f'{SRC}/{i}.png') for i in tqdm(IDS, desc='refs', ncols=90)}
    out = {}
    for sw_name, root, cleand in SWAPPERS:
        # clean 기준선 (해당 스와퍼 파이프라인)
        cvals = []
        for p in tqdm([f'{cleand}/{i}.png' for i in IDS if os.path.exists(f'{cleand}/{i}.png')], desc=f'{sw_name} clean', ncols=90):
            sid = os.path.basename(p)[:-4]
            if sid not in refs: continue
            c = cos(refs[sid], emb(p))
            if c is not None: cvals.append(c)
        ism_clean = float(np.mean(cvals)) if cvals else None
        out[sw_name] = {'ISM_clean': ism_clean, 'n_clean': len(cvals), 'settings': {}}
        for label, d in SETTINGS:
            dd = f'{root}/{d}'
            if not os.path.isdir(dd) or not glob.glob(dd + '/*.png'):
                continue
            vals = []
            for p in tqdm(sorted(glob.glob(dd + '/*.png')), desc=f'{sw_name} {label}', leave=False, ncols=90):
                sid = os.path.basename(p)[:-4]
                if sid not in refs: continue
                v = cos(refs[sid], emb(p))
                if v is not None: vals.append(v)
            if vals:
                ip = float(np.mean(vals))
                out[sw_name]['settings'][label] = {'ISM': ip, 'CIDR': cidr(ism_clean, ip), 'n': len(vals)}
    o = os.path.join(os.path.dirname(__file__), '..', 'weight_sweep_ism.json')
    json.dump(out, open(o, 'w'), indent=1)
    for sw, r in out.items():
        print(f"\n=== {sw}   ISM_clean={r['ISM_clean']:.3f} (n={r['n_clean']}) ===")
        print(f"{'lambda_v : lambda_a':24} {'ISM':>7} {'CIDR':>7} {'n':>3}")
        for k, v in r['settings'].items():
            print(f"{k:24} {v['ISM']:7.3f} {v['CIDR']:7.3f} {v['n']:3d}")
    print('\nsaved ->', os.path.normpath(o))
