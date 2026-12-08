# -*- coding: utf-8 -*-
"""t5fill256 config 생성기 — T5(runs/t5_v035i005, Original CW Qwen VAE·얼굴 마스크 τ 0.35/0.05, 20장)에 빠진 DiT 2모델(qwen2509·klein4b) 합성만 채운다.
공격은 하지 않는다: out/main/V035_I005 → T5 보호본 폴더 심볼릭 링크. 칸 = V035_I005 하나(+ run_cidr_cells 가 늘 돌리는 clean). 이미 있으면 덮어쓰지 않는다."""
import os, sys, json
E = "/data2/deepfake/exp256"; R = f"{E}/runs/t5fill256"
OUT = f"{R}/config.json"
if os.path.exists(OUT): sys.exit(f"{OUT} 이미 있음 — 덮어쓰지 않는다")
t5 = json.load(open(f"{E}/runs/t5_v035i005/config.json"))
C = dict(t5)
C.update({"name": "t5fill256",
          "plan": "사용자 지시(11-16) 'original cw qwen vae 0.35/0.05 지표 추출' — 20장 × 10모델 표를 만들기 위해 T5 에 없던 qwen2509·klein4b 합성만 추가",
          "out_root": f"{R}/out",
          "cells": [c for c in t5["cells"] if c["tag"] == "V035_I005"],
          "ids_file": f"{R}/ids_main.txt",
          "swap_models": ["qwen2509", "klein4b"]})
json.dump(C, open(OUT, "w"), ensure_ascii=False, indent=1)
print(f"wrote {OUT}")
