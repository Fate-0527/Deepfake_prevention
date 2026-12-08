# -*- coding: utf-8 -*-
"""3개 실험(ours 노이즈 3종) x 3 합성모델 x 3 방어 x 6지표 표 생성.
Run: <protect_image python> build_report.py
"""
import json, os
E = '/tmp/exp'
ism = json.load(open(f'{E}/ism_all.json'))
imp = json.load(open(f'{E}/imperceptibility.json'))

EXPS = [('실험1', 'prot_vaeonly',   'Ours (VAE-only, τ0.10)'),
        ('실험2', 'prot_ens_noeot', 'Ours (+netArc, GAN 타겟)'),
        ('실험3', 'prot_ours',      'Ours (+netArc +EOT, GAN+Diff 타겟)')]
BASE   = {'prot_faceshield': 'clean512'}      # 나머지는 clean1024
MODELS = ['simswap', 'instantid', 'qwen']
MLAB   = {'simswap': 'SimSwap (GAN)', 'instantid': 'InstantID (Diffusion)', 'qwen': 'Qwen (VAE)'}

def g(m, s, k):
    try: return ism[m][s][k]
    except (KeyError, TypeError): return None

def cidr(m, s):
    b  = BASE.get(s, 'clean1024')
    ic, ip = g(m, b, 'ism_mean'), g(m, s, 'ism_mean')
    if ic is None or ip is None: return None
    return 1 - (1 - ic) / (1 - ip)

def f(v, d=3):
    return 'NA' if v is None else f'{v:.{d}f}'

L = ['# 3 실험 x 3 합성모델 x 3 방어 x 6 지표 (CelebA-HQ N=30)', '',
     '- 은닉성(MSE/LPIPS/SSIM/PSNR) = 원본 vs 보호본, 각 방어의 네이티브 해상도',
     '- 합성지표(ISM/CIDR) = ArcFace(antelopev2) 소스얼굴 vs 스왑출력, CIDR = 1-(1-ISM_clean)/(1-ISM_prot)',
     '- clean 기준선: ours/DF-RAP -> clean@1024, FaceShield -> clean@512', '']

L += ['## clean 기준선 (ISM)', '',
      '| 해상도 | ' + ' | '.join(MLAB[m] for m in MODELS) + ' |',
      '|' + '---|' * (len(MODELS) + 1)]
for b in ['clean1024', 'clean512']:
    L.append(f'| {b} | ' + ' | '.join(f(g(m, b, "ism_mean")) for m in MODELS) + ' |')
L.append('')

for tag, ourkey, ourlab in EXPS:
    L += [f'## {tag} — ours = {ourlab}', '']
    rows = [(ourlab, ourkey), ('DF-RAP', 'prot_dfrap'), ('FaceShield', 'prot_faceshield')]
    L += ['### 은닉성 (원본 vs 보호본)', '',
          '| 방어 | 해상도 | MSE↓ | LPIPS↓ | SSIM↑ | PSNR↑ |', '|---|---|---|---|---|---|']
    for lab, k in rows:
        d = imp.get(k)
        L.append(f'| **{lab}** | — | 미측정 | 미측정 | 미측정 | 미측정 |' if not d else
                 f"| **{lab}** | {d['res']} | {d['MSE']:.6f} | {d['LPIPS']:.4f} | {d['SSIM']:.4f} | {d['PSNR']:.2f} |")
    L += ['', '### 합성지표 (ISM↓ / CIDR↑)', '',
          '| 방어 | 지표 | ' + ' | '.join(MLAB[m] for m in MODELS) + ' |',
          '|' + '---|' * (len(MODELS) + 2)]
    for lab, k in rows:
        L.append(f'| **{lab}** | ISM↓ | ' + ' | '.join(f(g(m, k, 'ism_mean')) for m in MODELS) + ' |')
        L.append('|  | CIDR↑ | ' + ' | '.join(f(cidr(m, k)) for m in MODELS) + ' |')
        L.append('|  | 보호율(<0.30) | ' + ' | '.join(
            'NA' if g(m, k, 'prot_rate') is None else f"{100*g(m,k,'prot_rate'):.0f}%" for m in MODELS) + ' |')
    L.append('')

txt = '\n'.join(L)
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'THREE_EXPERIMENTS.md')
open(p, 'w').write(txt)
print(txt)
print('\n->', os.path.normpath(p))
