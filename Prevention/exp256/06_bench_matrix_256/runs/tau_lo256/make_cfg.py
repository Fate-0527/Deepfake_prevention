# -*- coding: utf-8 -*-
"""tau_lo256 config 생성기 (설정값은 여기 한 곳에만 둔다). 이미 있으면 덮어쓰지 않는다."""
import os, sys, json
E = "/data2/deepfake/exp256"; R = f"{E}/runs/tau_lo256"
OUT = f"{R}/config.json"
if os.path.exists(OUT): sys.exit(f"{OUT} 이미 있음 — 덮어쓰지 않는다")
TV = [0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35]
TI = [0.65, 0.50, 0.35, 0.20, 0.05]
ref = json.load(open(f"{E}/runs/eot_ablate/config.json"))
remote = dict(json.load(open(f"{E}/runs/main_c065/config.json"))["remote"], root="/home/deepfake/exp256_assist/tau_lo256")
cells = []
for v in TV:
    for i in TI:
        tag = f"V{round(v*100):03d}_I{round(i*100):03d}"
        why = ("기준점. eot_ablate B_k4m25 의 img00000025 를 재사용(같은 설정·실효 시드 17730)"
               if tag == "V065_I065" else f"τ_vae {v:.2f} × τ_id {i:.2f} — 0.65/0.65 아래 격자(양수 τ_id)")
        cells.append({"tag": tag, "tau_vae": v, "tau_id": i, "intent": {"why": why}})
C = {
 "name": "tau_lo256",
 "plan": f"{E}/results/PLAN_tau256_gan_diff.md (v3, 0단계)",
 "purpose": "256 에서 확정 τ 0.65/0.65 가 최적인지 확인한다. combo_grid(0.85→0.65)는 0.65 아래를 모르고, "
            "s1 7×7 은 음수 τ_id 라 비교 대상이 아니다(사용자 11-11). 1장 × 8개 합성 모델 파일럿으로 "
            "0.65 아래의 가시성 경계와 계열별(DiT·GAN·Diff) 방어 변화를 함께 본다.",
 "question": "τ_vae 0.65→0.35, τ_id 0.65→0.05 로 내릴 때 보호본 노이즈는 어디서 보이기 시작하고, "
             "그 안쪽에서 계열 평균 CIDR 이 0.65/0.65 보다 0.03 이상 오르는 칸이 있는가 (후보만 낸다).",
 "script": ref["script"], "python": ref["python"], "src_dir": ref["src_dir"],
 "out_root": f"{R}/out",
 "gpus": [],
 "need_mib": 6000,
 "pairs_csv": f"{R}/pair1.csv",
 "pairs_canon": f"{E}/csv/clean_celeba.csv",
 "final_eval": False,
 "common": dict({k: v for k, v in ref["common"].items() if k not in ("tau_vae", "tau_id", "seed")},
                eot_k=4, seed=17730),
 "cells": cells,
 "ids_file": f"{R}/ids_main.txt",
 "pilot": {"cells": ["V065_I065"], "ids_file": f"{R}/ids_pilot.txt", "override": {},
           "why": "0.65/0.65 는 B_k4m25 자산을 재사용한다. 이 파일이 run_pool 원격 동등성 검증의 기준이다 — "
                  "Blackwell 에서 같은 시드로 재생성해 L2 상대차 5% 이내·viol 0 이어야 원격 투입."},
 "reference": {"desc": "eot_ablate B_k4m25 — 같은 스크립트·하이퍼, 0.65/0.65 칸 자산 재사용",
               "script": f"{E}/runs/eot_ablate/config.json",
               "must_match": ["eps", "eot_min", "steps", "bsearch", "c_init", "lr", "es_patience", "es_tol",
                              "r50_only", "w_vae", "w_id"],
               "same_ids_file": None},
 "remote": remote,
 "swap_models": ["klein9b", "qwen2511"],
 "baselines": [],
 "manual": {
  "A3": "모든 칸에서 w_vae = w_id = 1 이고 τ 만 바뀐다. τ 는 모두 1 미만이라 두 항이 켜져 있고, τ_id 는 0.05 까지 양수라 s1 의 음수 τ_id 체제가 아니다.",
  "A4": "tau_deep_256 이 bsearch 10 에서 0.20/0.20 까지 다섯 장 모두 viol 0 으로 도달했다. 이 격자의 최심 τ_vae 는 0.35 이고 τ_id 0.05 는 싸다(0.1당 약 0.3 dB). 첫 원격 작업(동등성 검증)이 0.65/0.65 를 재생성해 viol 0 을 확인하고, 칸마다 viol 을 provenance 에 남긴다.",
  "A5": "seed 17730 = eot_ablate seed 7730 + 1000·10 (img00000025 는 eot_ablate 목록 위치 k=10). run_pool 은 이 1장 목록(k=0)에 --seed 17730 을 넘기고 스크립트는 17730+rnd 를 쓴다 — B_k4m25 의 이 장과 같은 난수열이다. 그래서 must_match 에서 seed 만 뺐다.",
  "B3": "1장(img00000025, 타깃 img00029973) — 사용자 지시 '파일럿이니까 한 장 × 여러 합성 모델'(11-11). 8개 모델 모두 원본 합성이 소스 신원을 담고(results/clean_valid_gd256.csv), B_k4m25 후보 가운데 섭동이 가장 커 가시성 최악 조건이다. 후보 τ 까지만 내고 채택은 confirm20 20장 확인 뒤에 한다.",
  "C1": "칸 사이에는 τ 만 다르다(같은 이미지·시드·하이퍼·타깃·clean). 외부 비교군은 없다.",
  "C2": "제약 미달성(viol>0) 칸은 버리지 않고 보고한다. 보호본은 최선해(best-iterate)다.",
  "C3": "답하는 질문: 256 에서 0.65/0.65 아래(양수 τ_id)의 가시성 경계와, 그 안쪽에서 계열별 방어가 오르는지. 답하지 않는 것: τ 채택(20장 필요), 1024, 예산 정합 비교.",
  "D1": "스왑 8모델: klein9b·qwen2511(DiT, run_cidr_cells), SimSwap·BlendSwap·UniFace(GAN), InstantID·DiffSwap·DiffFace(Diff). 기본 추론 설정 불변. 1군 주지표는 IR-SE50(pdbench, 공격 r50 과 분리), ArcFace 는 교차검증.",
  "F1": "1장·256·CelebA-HQ 한정. 경계의 절대 위치는 장마다 다르다(tau_deep_256 5장에서 >8/255 1% 선이 0.50 전~0.35 근처). img00000025 는 τ 튜닝 풀이라 헤드라인에 쓰지 않는다.",
  "F2": "bsearch 10(사용자 결정 11-05), rounds_run 을 함께 보고한다. 무계 C&W 라 섭동이 비교군보다 크고 깊은 칸은 더 크다 — 예산 정합 비교라고 쓰지 않는다. 가시성은 사용자 육안으로 정한다."
 }
}
json.dump(C, open(OUT, "w"), ensure_ascii=False, indent=1)
print(f"wrote {OUT}: {len(cells)}칸")
