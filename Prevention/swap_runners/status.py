# -*- coding: utf-8 -*-
"""전체 계획 진행률 요약 (메일 본문용)."""
import os, glob
from datetime import datetime
CS='/data2/deepfake/DeepFake_Prevention/Prevention/qwen_edit_attack/celeba_study'
SRC=len(glob.glob(f'{CS}/sources_celebahq/*.png'))
DEF=['dfrap','faceshield','tafim','ours_t010','ours_t025']
MOD=['simswap','uniface','blendswap','diffswap','diffface','instantid','qwen2511','qwen2509','klein4b','klein9b']
def cnt(d): return len(glob.glob(d+'/*.png')) if os.path.isdir(d) else 0
L=[]
dl=datetime(2026,8,12,10,30); left=(dl-datetime.now()).total_seconds()/3600
L.append(f'=== 전체 진행 (마감까지 {left:.1f}h) ===\n')
p=[(d,cnt(f'/data2/deepfake/protected_m15/{d}')) for d in DEF]
tot=sum(c for _,c in p)
L.append(f'[1단계 보호본] {tot}/{SRC*len(DEF)} = {100*tot/(SRC*len(DEF)):.0f}%')
for d,c in p: L.append(f'    {d:12s} {c:3d}/{SRC}' + (' OK' if c>=SRC else ''))
c3=[(m,cnt(f'/data2/deepfake/clean_swaps_m15/{m}')) for m in MOD]
t3=sum(c for _,c in c3)
L.append(f'\n[3단계 clean 합성] {t3}/{SRC*len(MOD)} = {100*t3/(SRC*len(MOD)):.0f}%')
for m,c in c3: L.append(f'    {m:12s} {c:3d}/{SRC}' + (' OK' if c>=SRC else ''))
b=0
for d in glob.glob('/data2/deepfake/bench_m15/*'): b+=cnt(d)
try:
    import subprocess
    r=subprocess.run(['ssh','-p','2222','deepfake@BLACKWELL_HOST',
        'for d in /tmp/bench/*/; do ls $d*.png 2>/dev/null|wc -l; done'],capture_output=True,text=True,timeout=40)
    b+=sum(int(x) for x in r.stdout.split() if x.isdigit())
except Exception: pass
GOAL=SRC*len(MOD)*len(DEF)
L.append(f'\n[2단계 벤치마크] {b}/{GOAL} = {100*b/GOAL:.0f}%  (5방어 x 10모델 x {SRC})')
print('\n'.join(L))
