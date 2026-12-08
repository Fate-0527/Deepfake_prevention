# -*- coding: utf-8 -*-
"""fxid256_n6 config 생성기 (설정값은 여기 한 곳에만 둔다). 이미 있으면 덮어쓰지 않는다.
fxvo256_n6/make_cfg.py 를 고친 복사본 — 바뀐 것: 이름·경로, 칸 2개 = FLUX.2 VAE(마스크 해제) τ_vae 0.10 + r50 신원 항 τ_id {−0.20, −0.40},
스왑 9모델(fxlad256_n6 와 같은 목록). 이미지 6장·순서·시드 규약·나머지 하이퍼는 FX010(τ_id 0.05)과 같다(τ_id 만 다름)."""
import os, sys, json
E = "/data2/deepfake/exp256"; R = f"{E}/runs/fxid256_n6"
OUT = f"{R}/config.json"
if os.path.exists(OUT): sys.exit(f"{OUT} 이미 있음 — 덮어쓰지 않는다")
fx = json.load(open(f"{E}/runs/fxlad256_n6/config.json"))
remote = dict(fx["remote"], root="/home/deepfake/exp256_assist/fxid256_n6")
def cell(tag, ti, why):
    return {"tag": tag, "tau_vae": 0.10, "tau_id": ti, "vae": "flux2", "no_face_mask": True, "intent": {"why": why}}
cells = [
    cell("FI020", -0.20, "사용자 지시(11-16) 'flux vae 로 klein 교란 성공 — id 항으로 gan·diffusion 까지 교란되게', 앙상블은 보류(r50 단독). FX010(τ_id .05) 보다 r50 을 음수까지 민다."),
    cell("FI040", -0.40, "더 깊은 칸. GAN·Diff CIDR·FR 이 τ_id 를 따라 오르는지, 보호본 화질(윤곽선 노이즈)이 FaceShield ε12 수준(PSNR 36.6·SSIM .959) 위에 남는지."),
]
C = dict(fx)
C.update({
 "name": "fxid256_n6",
 "plan": "사용자 지시 파일럿 (11-16) — FLUX.2 VAE τ_vae .10 + r50 τ_id 사다리(−0.20, −0.40) × 6장 × 9모델, FX010(τ_id .05)·FV010(신원 항 끔)과 1:1 비교",
 "purpose": "FLUX VAE τ.10 은 klein 신원을 무너뜨리지만 GAN·Diff·Qwen 에는 전이되지 않는다(신원 항 r50 τ_id .05 로는 SimSwap·UniFace·DiffFace 에서 FaceShield ε12 에 짐). "
            "앙상블 없이 r50 신원 항을 음수까지 밀면 GAN·Diff 교란(지표)이 FaceShield 를 넘는지 본다.",
 "question": "r50 τ_id 를 0.05 → −0.20 → −0.40 으로 내리면 GAN·Diff 6모델의 ISM·CIDR·FR 인식률이 따라 오르는가, 보호본 PSNR·SSIM 비용은 얼마인가.",
 "out_root": f"{R}/out",
 "cells": cells,
 "ids_file": f"{R}/ids_main.txt",
 "pilot": {"cells": ["FI020"], "ids_file": f"{R}/ids_pilot.txt", "override": {},
           "why": "6장 자체가 파일럿(FX010·FV010 과 같은 6장으로 바로 비교)."},
 "remote": remote,
 "swap_models": ["klein9b", "klein4b", "qwen2511"],
})
C["manual"] = dict(fx["manual"])
C["manual"].update({
  "A3": "칸 2개: vae=flux2·no_face_mask·w_vae=w_id=1·r50 단독·τ_vae .10, τ_id −.20/−.40. FX010 과 τ_id 만 다르다.",
  "A4": "FX010 은 τ_id .05 를 c 3.9~31 로 도달. 음수 τ_id 는 c·L2 가 커질 것. 도달 여부는 viol 로 보고.",
  "A5": "seed 17730 + 1000·k (k = ids_main 위치) — fxlad256_n6 와 같은 ids_main 순서라 장별 시드가 FX010 과 같다.",
  "B3": "6장 = fxlad256_n6 와 같은 장(img00000025·10·39·06·38·17), 같은 순서. 타깃은 정본 역순 짝.",
  "C1": "비교 대상 = fxlad256_n6 FX010(τ_id .05), fxvo256_n6 FV010(신원 항 끔), matrix256 fs12(같은 6장). clean 합성은 fxlad256_n6 사본(같은 엔진·같은 짝, provenance_copies.tsv).",
  "C3": "답하는 질문: 앙상블 없이 r50 τ_id 만 깊게 해서 GAN·Diff 지표가 FaceShield 를 넘는가, 화질 비용(6장, 후보만). 답하지 않는 것: 채택(20장), Qwen(FLUX VAE 는 Qwen 에 전이 0).",
  "D1": "스왑: klein9b·klein4b·qwen2511(DiT, run_cidr_cells, Blackwell) + SimSwap·BlendSwap·UniFace·InstantID·DiffSwap·DiffFace(로컬 1쌍 실행). clean 은 fxlad 사본.",
  "F1": "6장·256·CelebA-HQ 검증셋. 파일럿이라 후보만 낸다.",
})
json.dump(C, open(OUT, "w"), ensure_ascii=False, indent=1)
print(f"wrote {OUT}: {len(cells)}칸")
