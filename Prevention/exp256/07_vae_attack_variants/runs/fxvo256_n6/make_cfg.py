# -*- coding: utf-8 -*-
"""fxvo256_n6 config 생성기 (설정값은 여기 한 곳에만 둔다). 이미 있으면 덮어쓰지 않는다.
qxlad256_n6/make_cfg.py 를 고친 복사본 — 바뀐 것: 이름·경로, 칸 1개 = FLUX.2 VAE(마스크 해제) τ_vae 0.10 · 신원 항 끔(w_id 0),
DiT 스왑 klein9b·klein4b. 이미지 6장·순서·시드 규약·나머지 하이퍼는 fxlad256_n6 FX010 과 같다(신원 항 유무만 다름)."""
import os, sys, json
E = "/data2/deepfake/exp256"; R = f"{E}/runs/fxvo256_n6"
OUT = f"{R}/config.json"
if os.path.exists(OUT): sys.exit(f"{OUT} 이미 있음 — 덮어쓰지 않는다")
fx = json.load(open(f"{E}/runs/fxlad256_n6/config.json"))
remote = dict(fx["remote"], root="/home/deepfake/exp256_assist/fxvo256_n6")
cells = [{"tag": "FV010", "tau_vae": 0.10, "tau_id": 0.05, "w_id": 0.0, "vae": "flux2", "no_face_mask": True,
          "intent": {"id": "off", "why": "사용자 지시(11-16) 'τ_id 도 0.05 처럼 낮지 않아도 교란되나 — 끄고 해보자'. FX010 에서 신원 항만 끈다(τ_id 값은 w_id 0 이라 무효). "
                     "보호본의 윤곽선 노이즈가 신원 항 몫인지, klein 신원 붕괴가 VAE 항만으로 나오는지 가른다."}}]
C = dict(fx)
C.update({
 "name": "fxvo256_n6",
 "plan": "사용자 지시 파일럿 (11-16) — FLUX.2 VAE 항 단독(신원 항 끔) τ_vae 0.10 × 6장, FX010 과 1:1 비교",
 "purpose": "FX010(FLUX VAE τ.10 + r50 τ_id .05)은 klein 신원을 무너뜨렸지만 보호본 윤곽선에 노이즈가 보인다(사용자). 신원 항을 끄면 노이즈가 사라지는지, klein 붕괴는 남는지 본다.",
 "question": "신원 항 없이 FLUX.2 VAE 전체 잠재 cos ≤ 0.10 만으로 klein9b·klein4b 보호본 합성의 신원이 무너지는가, 보호본 화질·윤곽선 노이즈는 FX010 대비 어떤가.",
 "out_root": f"{R}/out",
 "cells": cells,
 "ids_file": f"{R}/ids_main.txt",
 "pilot": {"cells": ["FV010"], "ids_file": f"{R}/ids_pilot.txt", "override": {},
           "why": "6장 자체가 파일럿(FX010 과 같은 6장으로 바로 비교)."},
 "remote": remote,
 "swap_models": ["klein9b", "klein4b"],
})
C["manual"] = dict(fx["manual"])
C["manual"].update({
  "A3": "칸 1개: vae=flux2·no_face_mask·w_vae=1·w_id=0(신원 항 끔)·τ_vae 0.10. FX010 과 w_id 만 다르다.",
  "A4": "FLUX 잠재는 FX010 에서 τ .10 을 c 3.9~31 로 도달(viol 0). 신원 항이 없으면 c 가 더 작을 것. 도달 여부는 viol 로 보고.",
  "A5": "seed 17730 + 1000·k (k = ids_main 위치) — fxlad256_n6 와 같은 ids_main 순서라 장별 시드가 FX010 과 같다.",
  "B3": "6장 = fxlad256_n6 와 같은 장(img00000025·10·39·06·38·17), 같은 순서. 타깃은 정본 역순 짝.",
  "C1": "비교 대상 = fxlad256_n6 FX010(같은 장·시드·하이퍼, 신원 항 r50 τ_id .05 켜짐). clean 합성은 이 런에서 같은 엔진으로 다시 만든다.",
  "C3": "답하는 질문: 보호본 노이즈가 신원 항 몫인가, klein 붕괴가 VAE 항만으로 나오는가(6장, 후보만). 답하지 않는 것: GAN·Diff·Qwen(신원 항이 없으면 FLUX 공격은 이들에 전이 0 — fluxvae256 측정).",
  "D1": "스왑: klein9b·klein4b(DiT, run_cidr_cells, Blackwell, clean 포함). 나머지 모델은 돌리지 않는다.",
  "F1": "6장·256·CelebA-HQ 검증셋. 파일럿이라 후보만 낸다.",
})
json.dump(C, open(OUT, "w"), ensure_ascii=False, indent=1)
print(f"wrote {OUT}: {len(cells)}칸")
