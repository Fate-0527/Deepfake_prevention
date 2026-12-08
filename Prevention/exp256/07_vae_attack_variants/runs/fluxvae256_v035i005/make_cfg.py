# -*- coding: utf-8 -*-
"""fluxvae256_v035i005 config 생성기 (설정값은 여기 한 곳에만 둔다). 이미 있으면 덮어쓰지 않는다.
nomask256_v035i005/make_cfg.py 복사본 — 바뀐 것: 이름·경로, 스크립트 attack_cw_vaesel.py(= attack_cw_nomask.py + --vae 선택만 추가),
칸 2개를 FLUX.2 VAE(--vae flux2) × {얼굴 마스크, 마스크 해제} 로."""
import os, sys, json
E = "/data2/deepfake/exp256"; R = f"{E}/runs/fluxvae256_v035i005"
OUT = f"{R}/config.json"
if os.path.exists(OUT): sys.exit(f"{OUT} 이미 있음 — 덮어쓰지 않는다")
nm = json.load(open(f"{E}/runs/nomask256_v035i005/config.json"))
remote = dict(nm["remote"], root="/home/deepfake/exp256_assist/fluxvae256_v035i005")
cells = [
    {"tag": "F_M_V035_I005", "tau_vae": 0.35, "tau_id": 0.05, "vae": "flux2", "no_face_mask": False,
     "intent": {"why": "사용자 지시(11-15) 'qwen encoder 가 아니라 flux vae encoder 를 교란하는 방법도'. VAE 항을 FLUX.2 VAE(klein 4B·9B 공통) "
                       "얼굴영역 잠재 cos 에. nomask256 의 M(Qwen VAE·마스크)과 인코더만 다르다."}},
    {"tag": "F_N_V035_I005", "tau_vae": 0.35, "tau_id": 0.05, "vae": "flux2", "no_face_mask": True,
     "intent": {"why": "같은 FLUX.2 VAE, 마스크 해제(잠재 전체 cos). nomask256 의 N(Qwen VAE·마스크 해제)과 인코더만 다르다."}},
]
C = dict(nm)
C.update({
 "name": "fluxvae256_v035i005",
 "plan": "사용자 지시 1장 파일럿 (11-15) — 그리드 육안 확인용, nomask256_v035i005 와 2×2(VAE × 마스크)",
 "purpose": "VAE 항의 인코더를 Qwen VAE 에서 FLUX.2 VAE(klein9b 가 쓰는 인코더)로 바꿔 1장 × 8모델로 본다. "
            "nomask256_v035i005(Qwen VAE × 마스크 유무)와 같은 이미지·시드·τ 라 인코더만 다른 비교가 된다.",
 "question": "FLUX.2 VAE 를 교란하면 klein9b(화이트박스)·qwen2511(전이)·GAN·Diff 의 보호본 합성이 눈에 달라지는가. 마스크 유무에 따라 어떤가.",
 "script": "/data2/deepfake/DeepFake_Prevention/Prevention/attack_cw_vaesel.py",
 "out_root": f"{R}/out",
 "cells": cells,
 "ids_file": f"{R}/ids_main.txt",
 "pilot": {"cells": ["F_M_V035_I005"], "ids_file": f"{R}/ids_pilot.txt", "override": {},
           "why": "동등성 기준 없음(새 인코더). --vae qwen 기본 경로는 attack_cw_nomask.py 와 코드 동일(diff 는 분기 추가뿐), "
                  "nomask256 의 M 칸이 그 경로의 원격 재현을 확인한다."},
 "reference": dict(nm["reference"], desc="tau_lo256 — 같은 하이퍼·같은 1장·같은 시드(인코더만 다름)"),
 "remote": remote,
})
C["manual"] = dict(nm["manual"])
C["manual"].update({
  "A3": "두 칸 모두 w_vae = w_id = 1, τ 0.35/0.05, vae=flux2 이고 no_face_mask 만 다르다. 두 항 모두 켜짐.",
  "A4": "FLUX.2 VAE 0.35 도달성: 스모크(60스텝, c=1000, bsearch 1)에서 얼굴영역 cos 0.938→0.253, viol 0. viol 은 그대로 보고.",
  "C1": "nomask256 의 M/N 과 인코더만 다르다(같은 이미지·시드·τ·하이퍼·타깃). τ_vae 0.35 는 인코더마다 다른 공간의 cos 라 같은 '세기'가 아니다 — 0줄(PSNR)을 같이 본다.",
  "C3": "답하는 질문: FLUX.2 VAE 교란이 육안 교란을 만드는가(1장, 후보만). 답하지 않는 것: 채택(20장 확인 필요), 예산 정합 비교.",
})
json.dump(C, open(OUT, "w"), ensure_ascii=False, indent=1)
print(f"wrote {OUT}: {len(cells)}칸")
