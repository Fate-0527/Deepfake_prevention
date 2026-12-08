# -*- coding: utf-8 -*-
"""attack_cw_unbounded.py 의 결과 json 에 전체 실행 인자(args)를 기록하게 한다.
파일럿 통과 기준 2번("json 의 설정값이 config 와 일치")을 검사하려면 lr·bsearch·c_init
등이 json 에 있어야 하는데, 지금은 tau·steps 만 남는다.

최적화 동작은 바꾸지 않는다(기록만 추가). 실행 중인 작업이 없을 때만 적용하고,
임시 파일에 쓴 뒤 교체한다. 이미 적용돼 있으면 아무것도 하지 않는다.
"""
import os, sys, ast, shutil, subprocess, time

P = "/data2/deepfake/DeepFake_Prevention/Prevention/attack_cw_unbounded.py"
OLD = '            "c_hist": c_hist\n        })'
NEW = ('            "c_hist": c_hist,\n'
       '            # 실행 인자 전체. 파일럿 점검이 config 와 대조하는 데 쓴다.\n'
       '            "args": {k: v for k, v in vars(args).items()\n'
       '                     if isinstance(v, (int, float, str, bool, type(None)))},\n'
       '        })')

src = open(P).read()
if '"args": {k: v for k, v in vars(args).items()' in src:
    print("[patch] 이미 적용됨 — 건너뜀"); sys.exit(0)

running = subprocess.run(["pgrep", "-f", "attack_cw_unbounded.py"], capture_output=True, text=True).stdout.split()
running = [p for p in running if p != str(os.getpid())]
if running:
    print(f"[patch] 실행 중인 공격 프로세스 {len(running)}개 — 적용 거부 (E4)"); sys.exit(1)

assert src.count(OLD) == 1, "패치 지점을 찾지 못함"
new = src.replace(OLD, NEW)
ast.parse(new)                                   # 문법 확인
bak = f"{P}.bak_{time.strftime('%m%d_%H%M')}"
shutil.copy2(P, bak)
tmp = P + ".tmp"
open(tmp, "w").write(new)
os.replace(tmp, P)                               # 원자적 교체
print(f"[patch] 적용 완료 (백업 {os.path.basename(bak)})")
