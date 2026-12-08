# -*- coding: utf-8 -*-
"""nomask256_v035i005 config 생성기 (설정값은 여기 한 곳에만 둔다). 이미 있으면 덮어쓰지 않는다.
t5_v035i005/make_cfg.py 복사본 — 바뀐 것: 이름·경로, 스크립트(attack_cw_nomask.py = attack_cw_unbounded.py + --no_face_mask 플래그만 추가,
diff 16줄), 1장(img00000025, seed 17730 = tau_lo256·T5 와 같은 난수), 칸 2개(마스크 대조 M · 마스크 해제 N)."""
import os, sys, json
E = "/data2/deepfake/exp256"; R = f"{E}/runs/nomask256_v035i005"
OUT = f"{R}/config.json"
if os.path.exists(OUT): sys.exit(f"{OUT} 이미 있음 — 덮어쓰지 않는다")
t5 = json.load(open(f"{E}/runs/t5_v035i005/config.json"))
remote = dict(t5["remote"], root="/home/deepfake/exp256_assist/nomask256_v035i005")
cells = [
    {"tag": "M_V035_I005", "tau_vae": 0.35, "tau_id": 0.05, "no_face_mask": False,
     "intent": {"why": "대조군. 얼굴 마스크(기존 방식) 0.35/0.05 를 같은 시드 17730 으로 재생성 — tau_lo256 V035_I005/img00000025 와 "
                       "L2 상대차 5% 이내·viol 0 이면 스크립트 기본 경로·원격 환경이 같다는 확인. 그리드에서 마스크 유무를 같은 clean 으로 비교."}},
    {"tag": "N_V035_I005", "tau_vae": 0.35, "tau_id": 0.05, "no_face_mask": True,
     "intent": {"why": "사용자 지시(11-15) 'VAE 얼굴 마스크하지 말고 tau 0.35, 0.05로 파일럿 이미지 실험 하나'. "
                       "VAE 항을 잠재 전체 cos 에 건다(τ_vae 0.35 = 전체 잠재 cos, 얼굴영역 τ 와 수치 비교 금지)."}},
]
C = {
 "name": "nomask256_v035i005",
 "plan": "사용자 지시 1장 파일럿 (11-15) — 그리드 육안 확인용",
 "purpose": "T5(τ 0.35/0.05, 얼굴 마스크)가 육안 미달이었다. VAE 항의 얼굴 마스크를 끄고(전체 잠재) 같은 τ 로 1장 × 8모델을 돌려 "
            "보호본 합성이 원본 합성과 눈에 달라지는지 5열 그리드로 본다.",
 "question": "마스크를 끄면(전체 잠재 cos ≤ 0.35) 같은 τ_id 0.05 에서 보호본 합성이 눈에 달라지는가. 보호본 화질 비용은 얼마인가.",
 "script": "/data2/deepfake/DeepFake_Prevention/Prevention/attack_cw_nomask.py",
 "python": t5["python"], "src_dir": t5["src_dir"],
 "out_root": f"{R}/out",
 "gpus": [],
 "need_mib": 6000,
 "pairs_csv": f"{E}/csv/clean_celeba.csv",
 "pairs_canon": f"{E}/csv/clean_celeba.csv",
 "final_eval": False,
 "common": dict({k: v for k, v in t5["common"].items() if k != "seed"}, seed=17730),
 "cells": cells,
 "ids_file": f"{R}/ids_main.txt",
 "pilot": {"cells": ["M_V035_I005"], "ids_file": f"{R}/ids_pilot.txt", "override": {},
           "why": "동등성 기준 = tau_lo256 V035_I005/img00000025 (마스크, seed 17730) 사본."},
 "reference": {"desc": "tau_lo256 — 같은 하이퍼·같은 1장·같은 시드, 마스크 0.35/0.05 칸",
               "script": f"{E}/runs/tau_lo256/config.json",
               "must_match": ["eps", "eot_min", "steps", "bsearch", "c_init", "lr", "es_patience", "es_tol",
                              "r50_only", "w_vae", "w_id", "eot_k", "seed"],
               "same_ids_file": f"{E}/runs/tau_lo256/ids_main.txt"},
 "remote": remote,
 "swap_models": ["klein9b", "qwen2511"],
 "baselines": [],
 "manual": {
  "A3": "두 칸 모두 w_vae = w_id = 1, τ 0.35/0.05 로 같고 no_face_mask 만 다르다. 두 항 모두 켜짐.",
  "A4": "마스크 칸은 tau_lo256 에서 bsearch 10·viol 0 으로 도달. 전체 잠재 0.35 는 nomask_1024(1024)에서 0.40·0.15 모두 viol 0 으로 도달했다. viol 은 그대로 보고.",
  "A5": "seed 17730 = tau_lo256·T5(img00000025, k=10) 와 같은 난수. 1장이라 k=0 → 17730.",
  "B3": "타깃은 정본 csv/clean_celeba.csv 역순 짝(img00000025 → img00029973). 정렬 zip 금지.",
  "C1": "칸 사이에는 마스크만 다르다(같은 이미지·시드·τ·하이퍼·타깃·clean).",
  "C2": "보호본은 최선해(best-iterate). viol>0 도 보고.",
  "C3": "답하는 질문: 마스크 해제가 육안 교란을 만드는가(1장, 후보만). 답하지 않는 것: 채택(20장 확인 필요), 예산 정합 비교.",
  "D1": "스왑 8모델: klein9b·qwen2511(DiT, run_cidr_cells, Blackwell), SimSwap·BlendSwap·UniFace(GAN), InstantID·DiffSwap·DiffFace(Diff). "
        "GAN·Diff 는 T5 와 같은 1쌍 실행. clean 도 이 런에서 다시 만들어 (4)·(5) 가 같은 엔진.",
  "F1": "1장·256·CelebA-HQ(검증셋 50쌍 안). 파일럿이라 후보만 낸다.",
  "F2": "bsearch 10. 무계 C&W 라 예산 정합 비교 아님. 가시성은 사용자 육안으로 정한다."
 }
}
json.dump(C, open(OUT, "w"), ensure_ascii=False, indent=1)
print(f"wrote {OUT}: {len(cells)}칸")
