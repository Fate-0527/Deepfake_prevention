# -*- coding: utf-8 -*-
"""qxlad256_n6 config 생성기 (설정값은 여기 한 곳에만 둔다). 이미 있으면 덮어쓰지 않는다.
fxlad256_n6/make_cfg.py 를 고친 복사본 — 바뀐 것: 이름·경로, 칸 1개 = Qwen VAE(마스크 해제) τ_vae 0.10 · τ_id 0.05,
DiT 스왑 4모델(qwen2509 추가). 이미지 6장·순서·시드 규약·나머지 하이퍼는 fxlad256_n6 와 같다(FX010 과 1:1 비교)."""
import os, sys, json
E = "/data2/deepfake/exp256"; R = f"{E}/runs/qxlad256_n6"
OUT = f"{R}/config.json"
if os.path.exists(OUT): sys.exit(f"{OUT} 이미 있음 — 덮어쓰지 않는다")
fx = json.load(open(f"{E}/runs/fxlad256_n6/config.json"))
remote = dict(fx["remote"], root="/home/deepfake/exp256_assist/qxlad256_n6")
cells = [{"tag": "QX010", "tau_vae": 0.10, "tau_id": 0.05, "vae": "qwen", "no_face_mask": True,
          "intent": {"why": "사용자 질문(11-16) 'qwen vae 를 0.1 까지 낮췄을 때 유의미해지는지' — FLUX VAE τ0.10(FX010)이 klein 신원을 무너뜨린 것과 같은 일이 Qwen 에서도 일어나는가. FX010 과 같은 6장·시드·하이퍼, VAE 만 Qwen."}}]
C = dict(fx)
C.update({
 "name": "qxlad256_n6",
 "plan": "사용자 지시 파일럿 (11-16) — Qwen VAE 손실(마스크 해제) τ_vae 0.10 × 6장, FLUX FX010 과 1:1 비교",
 "purpose": "FLUX.2 VAE 잠재 cos 를 0.10 까지 밀자 klein 이 소스를 버리고 타깃 얼굴을 그렸다(fxlad256_n6 FX010, 6장 중 5장 IR-SE50 비인식). "
            "같은 깊이(잠재 전체 cos 0.10)를 Qwen VAE 에 걸면 Qwen 2509·2511 출력에서도 같은 신원 붕괴가 나오는지, 그때 보호본 화질은 얼마인지 본다.",
 "question": "Qwen VAE 전체 잠재 cos ≤ 0.10 에서 qwen2509·qwen2511 보호본 합성의 신원이 무너지는가(ISM·FR·육안), 보호본 PSNR·SSIM 은 얼마인가.",
 "out_root": f"{R}/out",
 "cells": cells,
 "ids_file": f"{R}/ids_main.txt",
 "pilot": {"cells": ["QX010"], "ids_file": f"{R}/ids_pilot.txt", "override": {},
           "why": "6장 자체가 파일럿(1장 × 4모델보다 장 의존성이 커서 FX010 과 같은 6장으로 바로 비교)."},
 "remote": remote,
 "swap_models": ["qwen2511", "qwen2509", "klein9b", "klein4b"],
})
C["manual"] = dict(fx["manual"])
C["manual"].update({
  "A3": "칸 1개: vae=qwen·no_face_mask·w_vae=w_id=1·τ_vae 0.10·τ_id 0.05. FX010 과 vae 만 다르다.",
  "A4": "Qwen 전체 잠재는 nomask256 에서 τ .35 에 c≈336·PSNR 34.9. 0.10 은 c 가 더 커야 하므로 c_init 1000 에서 못 잡으면 bsearch 가 ×10 상향. 도달 여부는 viol 로 보고.",
  "A5": "seed 17730 + 1000·k (k = ids_main 위치) — fxlad256_n6 와 같은 ids_main 순서라 장별 시드가 FX010 과 같다.",
  "B3": "6장 = fxlad256_n6 와 같은 장(img00000025·10·39·06·38·17), 같은 순서. 타깃은 정본 역순 짝.",
  "C1": "비교 대상 = fxlad256_n6 FX010(같은 장·시드·하이퍼, FLUX.2 VAE). clean 합성은 이 런에서 같은 엔진으로 다시 만든다.",
  "C3": "답하는 질문: Qwen VAE 를 같은 깊이로 밀면 Qwen 출력 신원이 무너지는가, 화질 비용은 얼마인가(6장, 후보만). 답하지 않는 것: 벤치마크 채택(화질 조건 별도), GAN·Diff(신원 항은 FX010 과 같아 생략).",
  "D1": "스왑: qwen2511·qwen2509·klein9b·klein4b(DiT, run_cidr_cells, Blackwell, clean 포함). GAN·Diff 는 돌리지 않는다.",
  "F1": "6장·256·CelebA-HQ 검증셋. 파일럿이라 후보만 낸다.",
})
json.dump(C, open(OUT, "w"), ensure_ascii=False, indent=1)
print(f"wrote {OUT}: {len(cells)}칸")
