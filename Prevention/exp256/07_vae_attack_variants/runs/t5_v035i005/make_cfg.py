# -*- coding: utf-8 -*-
"""t5_v035i005 config 생성기 (설정값은 여기 한 곳에만 둔다). 이미 있으면 덮어쓰지 않는다.
tau_lo256/make_cfg.py 복사본 — 바뀐 것: 이름·경로, 20장 목록(confirm20 순서), seed 7730(목록 위치 k 로 +1000·k), 칸 2개."""
import os, sys, json
E = "/data2/deepfake/exp256"; R = f"{E}/runs/t5_v035i005"
OUT = f"{R}/config.json"
if os.path.exists(OUT): sys.exit(f"{OUT} 이미 있음 — 덮어쓰지 않는다")
ref = json.load(open(f"{E}/runs/eot_ablate/config.json"))
remote = dict(json.load(open(f"{E}/runs/main_c065/config.json"))["remote"], root="/home/deepfake/exp256_assist/t5_v035i005")
cells = [
    {"tag": "V065_I065", "tau_vae": 0.65, "tau_id": 0.65,
     "intent": {"why": "기준선. eot_ablate B_k4m25 20장 사본(같은 설정·bsearch 10·seed 7730+1000k). 짝지은 비교의 기준."}},
    {"tag": "V035_I005", "tau_vae": 0.35, "tau_id": 0.05,
     "intent": {"why": "사용자 선택 후보(11-12 '0.35, 0.05로 진행해서 지표랑 그리드 뽑아줘'). 보호본 PSNR ~35 목표. "
                       "img00000025 는 tau_lo256 의 같은 설정·같은 시드(17730) 결과를 재사용."}},
]
C = {
 "name": "t5_v035i005",
 "plan": f"{E}/results/PLAN_tau256_gan_diff.md (v3, Task T5 — 1단계 20장 확인)",
 "purpose": "tau_lo256 파일럿(1장)에서 사용자가 고른 τ 0.35/0.05 를 confirm20 20장 × 8모델에서 확인한다. "
            "1순위 기준은 육안(원본 합성 vs 보호본 합성이 눈에 다른가)과 FR 임계 PSR, 그다음 CIDR·0~3줄 지표.",
 "question": "τ 0.35/0.05 (보호본 PSNR ~35) 에서 보호본 합성이 원본 합성과 눈에 달라지는가, 인식기 임계 아래로 떨어지는 장이 있는가, "
             "기준 0.65/0.65 대비 ISM 이 계열별로 얼마나 내려가는가(짝지은 95% CI).",
 "script": ref["script"], "python": ref["python"], "src_dir": ref["src_dir"],
 "out_root": f"{R}/out",
 "gpus": [],
 "need_mib": 6000,
 "pairs_csv": f"{E}/csv/clean_celeba.csv",
 "pairs_canon": f"{E}/csv/clean_celeba.csv",
 "final_eval": False,
 "common": dict({k: v for k, v in ref["common"].items() if k not in ("tau_vae", "tau_id", "seed")},
                eot_k=4, seed=7730),
 "cells": cells,
 "ids_file": f"{R}/ids_main.txt",
 "pilot": {"cells": ["V065_I065"], "ids_file": f"{R}/ids_pilot.txt", "override": {},
           "why": "run_pool 원격 동등성 검증 기준 — img00000011(k=0) 의 B_k4m25 를 Blackwell 에서 seed 7730 으로 재생성해 "
                  "L2 상대차 5% 이내·viol 0 이어야 원격 투입."},
 "reference": {"desc": "eot_ablate B_k4m25 — 같은 스크립트·하이퍼, 0.65/0.65 칸 자산 재사용",
               "script": f"{E}/runs/eot_ablate/config.json",
               "must_match": ["eps", "eot_min", "steps", "bsearch", "c_init", "lr", "es_patience", "es_tol",
                              "r50_only", "w_vae", "w_id", "seed"],
               "same_ids_file": f"{E}/runs/eot_ablate/ids_main.txt"},
 "remote": remote,
 "swap_models": ["klein9b", "qwen2511"],
 "baselines": [],
 "manual": {
  "A3": "두 칸 모두 w_vae = w_id = 1 이고 τ 만 다르다. τ 는 모두 1 미만·양수라 두 항이 켜져 있다.",
  "A4": "tau_lo256 에서 V035_I005 가 bsearch 10·viol 0 으로 도달했다(1장). 칸마다 viol 을 provenance 에 남기고 viol>0 도 버리지 않는다.",
  "A5": "seed 7730 = eot_ablate 와 같다. run_pool 은 장마다 7730+1000·k (k = ids_main 위치) 를 넘긴다 — B_k4m25 와 같은 난수열이고, "
        "img00000025(k=10) 는 17730 이라 tau_lo256 결과와 같다(그래서 재사용).",
  "B3": "confirm20 20장 = eot_ablate ids_main 순서 그대로. 타깃은 정본 csv/clean_celeba.csv 역순 짝(정렬 zip 금지).",
  "C1": "칸 사이에는 τ 만 다르다(같은 이미지·시드·하이퍼·타깃·clean). 외부 비교군은 없다.",
  "C2": "보호본은 최선해(best-iterate). 제약 미달성(viol>0) 장도 보고한다.",
  "C3": "답하는 질문: 0.35/0.05 가 20장에서 육안·PSR·ISM 으로 기준선보다 나은가. 답하지 않는 것: 200쌍 헤드라인(2단계, 승인 필요), 예산 정합 비교.",
  "D1": "스왑 8모델: klein9b·qwen2511(DiT, run_cidr_cells, Blackwell), SimSwap·BlendSwap·UniFace(GAN), InstantID·DiffSwap·DiffFace(Diff). "
        "GAN·Diff 는 tau_lo256 과 같은 1쌍 실행(장마다)으로 clean·두 칸 모두 같은 방식. 1줄 주지표는 IR-SE50(pdbench).",
  "F1": "20장·256·CelebA-HQ 한정. confirm20 은 τ 튜닝 풀이라 헤드라인에 쓰지 않는다.",
  "F2": "bsearch 10, rounds_run 함께 보고. 무계 C&W 라 섭동이 비교군보다 크다 — 예산 정합 비교라고 쓰지 않는다. 가시성은 사용자 육안으로 정한다."
 }
}
json.dump(C, open(OUT, "w"), ensure_ascii=False, indent=1)
print(f"wrote {OUT}: {len(cells)}칸")
