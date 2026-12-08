# -*- coding: utf-8 -*-
"""odeep256_p1 config 생성기 (설정값은 여기 한 곳에만). 이미 있으면 덮어쓰지 않는다.
t5_v035i005/config.json 을 바탕으로 — 바뀐 것: 이름·경로, 이미지 1장(img00000025, T5 의 k=10 → 시드 17730 그대로),
칸 4개(τ 만 다름), 스왑 10모델. 스크립트·하이퍼·시드는 T5 V035_I005 img00000025 와 같다(그 결과가 이 파일럿의 기준 칸)."""
import os, sys, json
E = "/data2/deepfake/exp256"; R = f"{E}/runs/odeep256_p1"
OUT = f"{R}/config.json"
if os.path.exists(OUT): sys.exit(f"{OUT} 이미 있음 — 덮어쓰지 않는다")
t5 = json.load(open(f"{E}/runs/t5_v035i005/config.json"))
common = dict(t5["common"], seed=17730)          # T5 의 img00000025(k=10) 실효 시드 = 7730 + 1000·10
def cell(tag, tv, ti, why): return {"tag": tag, "tau_vae": tv, "tau_id": ti, "intent": {"why": why}}
cells = [
 cell("V035_IM020", 0.35, -0.20, "τ_id 만 깊게(.05→−.20). τ_id 는 싸다(0.1당 ~0.3dB). GAN·Diff 가 τ_id 를 따라 FS12 에 닿는지."),
 cell("V035_IM050", 0.35, -0.50, "τ_id 더 깊게(−.50 = 원 스크립트 기본값). SimSwap·DiffFace(IRSE-101)·UniFace 가 따라오는지, 포화 여부."),
 cell("V025_I005", 0.25, 0.05, "τ_vae 만 깊게(.35→.25, ~−2.3dB). Qwen 2509/2511 이 τ_vae 를 따라 FS12 를 넘는지."),
 cell("V025_IM050", 0.25, -0.50, "두 축 모두 깊게. 지표 상한 — 화질(표 1)이 FS12 아래로 얼마나 떨어지는지."),
]
C = dict(t5)
C.update({
 "name": "odeep256_p1",
 "plan": "사용자 지시(11-16) 'original cw qwen vae + 얼굴 마스크에서 τ_vae .35·τ_id .05 보다 더 낮게 — FaceShield ε12 보다 모든 지표가 높게'. 1장 × 10모델 파일럿.",
 "purpose": "T5(.35/.05) 는 20장에서 FS12 에 SimSwap·DiffFace·UniFace·Qwen 칸과 표 1 SSIM 을 진다. τ 를 더 내리면 진 칸이 뒤집히는지, 화질 비용은 얼마인지 본다.",
 "question": "τ_id(−.20/−.50)·τ_vae(.25) 를 내리면 1장에서 10모델 ISM·CIDR·합성 PSNR/SSIM·ArcF/VGG 가 FS12 를 넘는가, 보호본 PSNR·SSIM 은 FS12 대비 어디인가.",
 "out_root": f"{R}/out",
 "common": common,
 "cells": cells,
 "ids_file": f"{R}/ids_main.txt",
 "pilot": {"cells": ["V035_IM020"], "ids_file": f"{R}/ids_pilot.txt", "override": {},
           "why": "1장 자체가 파일럿(사용자 규칙: 1장 × 여러 모델). 기준 칸 = T5 V035_I005 img00000025(같은 스크립트·시드)."},
 "reference": {"desc": "t5_v035i005 — 같은 스크립트·하이퍼·시드 규약(img00000025 seed 17730)",
               "script": f"{E}/runs/t5_v035i005/config.json",
               "must_match": ["eps", "eot_min", "steps", "bsearch", "c_init", "lr", "es_patience", "es_tol", "r50_only", "w_vae", "w_id", "eot_k"]},
 "remote": dict(t5["remote"], root="/home/deepfake/exp256_assist/odeep256_p1"),
 "swap_models": ["klein9b", "klein4b", "qwen2511", "qwen2509"],
})
C["manual"] = dict(t5["manual"])
C["manual"].update({
 "A3": "칸 4개 모두 w_vae = w_id = 1, r50 단독, 얼굴 마스크(기본). τ 만 다르다. τ_id 음수는 원 스크립트 기본값(−0.50) 범위라 정상.",
 "A4": "τ_vae .25 는 L2 ~8·PSNR ~34 예상(tau-perturbation-cost-256). 도달 여부는 viol 로 보고, viol>0 도 버리지 않는다.",
 "A5": "seed 17730 = T5 의 img00000025(k=10) 실효 시드. 이 런은 1장이라 k=0 → 17730 + 0.",
 "B3": "img00000025 ↔ 타깃 img00029973 (정본 역순 짝, decoy256_p1 pairs 사본).",
 "C1": "비교 = T5 V035_I005 img00000025(같은 시드·스크립트, τ 만 다름), FaceShield ε12(matrix256 같은 장). clean 합성은 T5·t5fill 사본(같은 엔진·같은 짝) → 신규 칸과 T5 칸이 같은 clean 을 공유.",
 "C3": "답하는 질문: τ 를 더 내리면 FS12 대비 진 칸이 뒤집히는가(1장, 후보만). 답하지 않는 것: 채택(20장 확인 필요), 예산 정합 비교.",
 "D1": "스왑 10모델: DiT 4(klein9b·klein4b·qwen2511·qwen2509, run_cidr_cells, Blackwell) + GAN·Diff 6(로컬 1쌍 실행, GPU1·CPU). GPU0 은 남의 학습 작업이 써서 쓰지 않는다.",
 "F1": "1장·256·CelebA-HQ 검증셋(val50). 파일럿이라 후보만 낸다.",
 "F2": "bsearch 10. 무계 C&W 라 예산 정합 비교 아님. 가시성은 사용자 육안으로 정한다.",
})
json.dump(C, open(OUT, "w"), ensure_ascii=False, indent=1)
print(f"wrote {OUT}: {len(cells)}칸")
