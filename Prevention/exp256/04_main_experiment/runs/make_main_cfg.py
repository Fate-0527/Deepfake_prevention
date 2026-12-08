# -*- coding: utf-8 -*-
"""메인 실험 config 생성 (설정값이 존재하는 유일한 곳 — A1).
τ_vae = τ_id = 0.65, original(무제약) C&W, CelebA-HQ 평가셋 소스 200 : 타깃 200 (1:1)
= 홀드아웃 148쌍 + 보충 52쌍. τ 선정에 쓴 튜닝 50쌍과 같은 인물 중복 2쌍은 포함하지 않는다.
사용: make_main_cfg.py
"""
import json, os

E = "/data2/deepfake/exp256"
R = f"{E}/runs/main_c065"
os.makedirs(R, exist_ok=True)

TEST = [l.strip() for l in open(f"{E}/val/ids_test150.txt") if l.strip()]
TUNE = [l.strip() for l in open(f"{E}/val/ids50.txt") if l.strip()]
C20 = set(l.strip() for l in open(f"{E}/runs/confirm20/ids_main.txt") if l.strip())
assert not set(TEST) & set(TUNE)
# 평가셋 200 = 홀드아웃 150 - 같은 인물 중복 2 + 보충 52 (build_eval_extra.py). τ 를 고른 튜닝 50쌍은 평가에서 뺀다.
import csv
DROP = [l.split("\t")[0] for l in open(f"{E}/val/eval_drop.tsv").read().splitlines()[1:] if l.strip()]
EXTRA = [l.strip() for l in open(f"{E}/val/ids_extra.txt") if l.strip()]
assert set(DROP) <= set(TEST) and not set(EXTRA) & (set(TEST) | set(TUNE))
ALL = [i for i in TEST if i not in DROP] + EXTRA
assert len(ALL) == 200 == len(set(ALL)), len(ALL)
open(f"{E}/val/ids_eval200.txt", "w").write("\n".join(ALL) + "\n")
canon = {r["pair_id"]: r for r in csv.DictReader(open(f"{E}/csv/clean_celeba.csv"))}
extra = {r["pair_id"]: r for r in csv.DictReader(open(f"{E}/csv/pairs_extra_celeba.csv"))}
PAIRS_EVAL = f"{E}/csv/clean_celeba_eval200.csv"
with open(PAIRS_EVAL, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["pair_id", "source", "target"])
    for i in ALL:
        r = canon.get(i) or extra[i]; w.writerow([i, r["source"], r["target"]])
open(f"{R}/ids_main.txt", "w").write("\n".join(ALL) + "\n")
# 파일럿은 confirm20 에 안 쓴 튜닝 풀 이미지 2장
pilot = [i for i in TUNE if i not in C20][:2]
open(f"{R}/ids_pilot1.txt", "w").write("\n".join(pilot) + "\n")

cfg = {
 "name": "main_c065",
 "purpose": "최종 메인 실험. τ_vae=τ_id=0.65 (조합 격자 최심 칸, 육안상 비가시) 의 original C&W 보호본을 "
            "CelebA-HQ 평가셋 200쌍(홀드아웃 148 + 보충 52)에 만들고 DiT 4종 스왑으로 비교군과 같은 표에서 비교한다.",
 "question": "τ 0.65/0.65 보호가 200쌍에서 비교군(FaceShield 8/12, Initiative, Anti-Forgery, DF-RAP) 대비 "
             "CIDR·PSR·화질에서 어떤가.",
 "script": "/data2/deepfake/DeepFake_Prevention/Prevention/attack_cw_unbounded.py",
 "python": "/home/deepfake/miniforge3/envs/instantid/bin/python",
 "src_dir": f"{E}/src256/celeba",
 "out_root": f"{R}/out",
 "gpus": [0, 1],
 "need_mib": 6000,
 "pairs_csv": None,
 "pairs_canon": PAIRS_EVAL,
 "final_eval": True,
 "common": {"eps": 8.0, "eot_k": 4, "eot_min": 0.25, "steps": 800, "bsearch": 40,
            "c_init": 1000, "lr": 0.003, "seed": 7730, "es_patience": 8,
            "es_tol": 0.005, "log_steps": 0, "r50_only": True},
 "cells": [{"tag": "c065", "tau_vae": 0.65, "tau_id": 0.65, "w_vae": 1.0, "w_id": 1.0,
            "intent": {"why": "combo_grid 최심 칸. 3장 전체 보기 육안 판정에서 노이즈 비가시"}}],
 "ids_file": f"{R}/ids_main.txt",
 "pilot": {"cells": ["c065"], "ids_file": f"{R}/ids_pilot1.txt", "override": {},
           "why": "2장으로 파이프라인만 확인한다. viol=0, 설정 기록 일치, "
                  "시간 추정. 이 출력은 Blackwell 동등성 검증의 기준으로도 쓴다."},
 "reference": {
   "desc": "confirm20 — 같은 스크립트·하이퍼·시드. ★칸(C_V065_I065)이 이 설정의 튜닝 풀 근거다",
   "script": f"{E}/runs/confirm20/config.json",
   "must_match": ["steps", "lr", "c_init", "seed", "bsearch", "es_patience",
                  "es_tol", "eot_k", "eot_min", "eps", "r50_only"],
   "same_ids_file": None},
 "remote": {
   "host": "deepfake@BLACKWELL_HOST", "port": "2222",
   "python": "/home/deepfake/miniforge3/envs/instantid/bin/python",
   "root": "/home/deepfake/exp256_assist/main_c065",
   "weights": "/home/deepfake/exp256_assist/weights",
   "antelope_root": "/home/deepfake/Proactive_Defense/InstantID-faceswap",
   "gate": "남의 연산 작업이 없을 때만 투입 (2026-10-31 사용자 결정)",
   "l2_tol": 0.05},
 "swap_models": ["klein9b", "klein4b", "qwen2511", "qwen2509"],
 "baselines": ["fs8", "fs12", "init", "anti", "dfrap"],
 "manual": {
   "A1": "설정값은 이 생성기 한 곳에만 있다. 보호본 하이퍼는 confirm20 과 must_match 11개로 묶인다.",
   "A3": "두 항 모두 켠다(w_vae=w_id=1). VAE 항은 DiT 가 얼굴을 복원하는 경로라 끄지 않는다.",
   "A4": "파일럿은 2장(confirm20 미사용분)으로 viol=0·설정 기록·시간만 본다.",
   "A5": "seed=7730. 이미지 단위 풀 러너는 한 장씩 돌리므로 --seed 7730+1000k 로 넘겨 "
         "200장 목록을 한 번에 돌린 것과 같은 난수를 쓴다(k=목록 내 위치, 스크립트 시드식 seed+1000·idx+rnd).",
   "B1": "보호 단계는 스왑이 없다. 스왑은 run_cidr_cells.py 가 정본 csv/clean_celeba.csv 역순 짝에서만 가져온다.",
   "B2": "최종 평가 — 평가셋 200쌍 = 홀드아웃 148 + 보충 52 (val/ids_eval200.txt). τ 를 고른 튜닝 50쌍(combo_grid·confirm20)은 이미지·신원 모두 평가셋과 겹치지 않는다(2026-10-31 사용자 결정).",
   "B3": "200쌍, 소스:타깃 1:1. 보충 52쌍은 기존 200쌍과 같은 규칙(얼굴 1개, det≥0.60, 나이≥21, 신원 고유, 소스 오름차순·타깃 내림차순)으로 이어서 뽑았고, 그 규칙이 기존 200쌍을 재현함을 확인했다(build_eval_extra.py verify).",
   "C1": "비교군은 홀드아웃 150쌍은 기존 자산을 재사용하고 보충 52쌍은 같은 명령으로 새로 만든다(build_extra_baselines.sh). clean 은 이번 세션에서 같은 200장으로 "
         "다시 스왑해 원격 환경 재현성을 검증하고, 표의 분모는 비교군과 같은 기존 clean 을 쓴다.",
   "C2": "제약 미달성(viol>0) 이미지는 버리지 않고 개수를 보고한다. 보호본은 최선해(best-iterate)다.",
   "C3": "답하는 질문: 이 한 설정의 200쌍 성능. 예산-성능 곡선이나 τ 최적성은 답하지 않는다.",
   "D1": "스왑 모델 4종: klein9b, klein4b(전이), qwen2511(VAE 화이트박스), qwen2509. 기본 추론 설정 불변.",
   "F1": "결론은 CelebA-HQ 200쌍·256px·DiT 4종 한정. VGGFace2 는 별도.",
   "F2": "C&W 는 L∞ 상한 대신 c 로 섭동 크기를 조절하며 L2 를 최소화한다. L∞ 는 국소적으로 비교군보다 클 수 있으나(격자 3장 13~18) PSNR 은 45~48dB 로 PGD 계열 비교군(34~37dB)보다 높다. 섭동량 비교는 L∞ 가 아닌 L2·PSNR·SSIM·LPIPS 로 한다.",
 },
}
json.dump(cfg, open(f"{R}/config.json", "w"), ensure_ascii=False, indent=1)
print(f"-> {R}/config.json  (소스 {len(ALL)}장, 파일럿 {pilot})")
