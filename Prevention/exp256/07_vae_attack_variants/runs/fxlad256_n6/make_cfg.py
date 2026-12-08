# -*- coding: utf-8 -*-
"""fxlad256_n6 config 생성기 (설정값은 여기 한 곳에만 둔다). 이미 있으면 덮어쓰지 않는다.
fluxvae256_v035i005/make_cfg.py 를 고친 복사본 — 바뀐 것: 이름·경로, 6장(img00000025 + 5장), 칸 3개 = FLUX.2 VAE·마스크 해제 × τ_vae {0.35, 0.20, 0.10}
(τ_id 0.05 고정), DiT 스왑에 klein4b 추가(같은 FLUX.2 VAE)."""
import os, sys, json
E = "/data2/deepfake/exp256"; R = f"{E}/runs/fxlad256_n6"
OUT = f"{R}/config.json"
if os.path.exists(OUT): sys.exit(f"{OUT} 이미 있음 — 덮어쓰지 않는다")
fx = json.load(open(f"{E}/runs/fluxvae256_v035i005/config.json"))
remote = dict(fx["remote"], root="/home/deepfake/exp256_assist/fxlad256_n6")
def cell(tag, tv, why):
    return {"tag": tag, "tau_vae": tv, "tau_id": 0.05, "vae": "flux2", "no_face_mask": True, "intent": {"why": why}}
cells = [
    cell("FX035", 0.35, "fluxvae256 F_N 과 같은 설정(사용자가 klein9b 흰 줄을 확인한 칸). img00000025 는 그 결과 사본(같은 시드 17730), 나머지 5장에서 재현 여부."),
    cell("FX020", 0.20, "사용자 지시(11-15) 'tau 값을 더 낮춰서'. FX035 가 PSNR 46.6 이라 예산 여유가 크다."),
    cell("FX010", 0.10, "더 깊은 칸. 흰 줄이 진해지는지와 보호본 비가시성(PSNR·LPIPS)이 어디까지 유지되는지."),
]
C = dict(fx)
C.update({
 "name": "fxlad256_n6",
 "plan": "사용자 지시 파일럿 (11-15) — FLUX.2 VAE 손실(얼굴 마스크 없음) τ 사다리 × 6장, 그리드 육안 확인",
 "purpose": "fluxvae256 1장 파일럿에서 FLUX.2 VAE·마스크 해제(τ .35/.05)가 PSNR 46.6 으로 klein9b 출력에 흰 줄을 냈다(사용자 육안 확인). "
            "τ_vae 를 0.20·0.10 으로 낮춰 흰 줄이 진해지는지, 다른 5장에서도 같은 무늬가 나오는지 본다.",
 "question": "FLUX.2 VAE 전체 잠재 cos 를 0.35→0.20→0.10 으로 내리면 klein9b·klein4b 보호본 합성의 흰 무늬가 6장 모두에서 나타나는가, 보호본은 비가시로 남는가.",
 "script": "/data2/deepfake/DeepFake_Prevention/Prevention/attack_cw_vaesel.py",
 "out_root": f"{R}/out",
 "cells": cells,
 "ids_file": f"{R}/ids_main.txt",
 "pilot": {"cells": ["FX035"], "ids_file": f"{R}/ids_pilot.txt", "override": {},
           "why": "img00000025 의 FX035 = fluxvae256_v035i005 F_N 사본(같은 스크립트·인자·시드 17730)."},
 "remote": remote,
 "swap_models": ["klein9b", "klein4b", "qwen2511"],
 "reference": {k: v for k, v in fx["reference"].items() if k != "same_ids_file"} | {"desc": "tau_lo256 — 같은 하이퍼·시드 규약(이미지 목록은 의도적으로 6장으로 늘림)"},
})
C["manual"] = dict(fx["manual"])
C["manual"].update({
  "A3": "세 칸 모두 vae=flux2·no_face_mask·w_vae=w_id=1·τ_id 0.05 이고 τ_vae 만 다르다.",
  "A4": "FX035 는 fluxvae256 에서 c 9.8·viol 0 으로 쉽게 도달. 0.20·0.10 도달 여부는 viol 로 보고.",
  "A5": "seed 17730 + 1000·k (k = ids_main 위치). img00000025 가 k=0 이라 fluxvae256 F_N 과 같은 시드.",
  "B3": "6장 = img00000025(기존 파일럿) + confirm20 중 klein9b·qwen2511 원본 합성이 유효(IR-SE50 ≥ .322·ArcFace ≥ .238, T5 표준 엔진)한 장에서 성별·나이·피부·배경이 겹치지 않게 고른 5장(10·39·06·38·17). 타깃은 정본 역순 짝.",
  "C1": "칸 사이에는 τ_vae 만 다르다. Qwen VAE 칸과의 비교는 nomask256·fluxvae256 (img00000025 만).",
  "C3": "답하는 질문: 흰 무늬가 다른 장에서도 나오는가, τ 를 낮추면 진해지는가(6장, 후보만). 답하지 않는 것: 채택(20장), Qwen 계열 방어(이 손실은 Qwen VAE 를 안 건드린다).",
  "D1": "스왑: klein9b·klein4b·qwen2511(DiT, run_cidr_cells, Blackwell) + SimSwap·BlendSwap·UniFace·InstantID·DiffSwap·DiffFace(로컬 1쌍 실행). clean 도 이 런에서 다시 만든다.",
  "F1": "6장·256·CelebA-HQ 검증셋. 파일럿이라 후보만 낸다.",
})
json.dump(C, open(OUT, "w"), ensure_ascii=False, indent=1)
print(f"wrote {OUT}: {len(cells)}칸")
