# -*- coding: utf-8 -*-
"""20장 확인 실험 config 생성.
combo_grid 와 공격·하이퍼를 전부 동일하게 두고 이미지만 20장으로 늘린다.
사용: make_confirm_cfg.py <clean_ism_200.json> <N>
"""
import json, os, sys, statistics as st

E = "/data2/deepfake/exp256"
R = f"{E}/runs/confirm20"
ISM = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 20
os.makedirs(R, exist_ok=True)

d = json.load(open(ISM))
TEST = set(l.strip() for l in open(f"{E}/val/ids_test150.txt") if l.strip())
pool = [i for i in d if "klein9b" in d[i] and i not in TEST]      # 튜닝 풀 50장
assert len(pool) >= N, f"튜닝 풀 {len(pool)}장 < N={N}"

# 층화추출: clean ISM 으로 정렬해 N 개 구간의 중앙 원소를 뽑는다.
# CIDR 천장 = clean ISM 이므로 표본 평균이 모집단과 어긋나면 비교가 깨진다.
# 상위 N 장(낙관 편향)도, 3장 격자처럼 우연히 하위에 몰린 표본(비관 편향)도 피한다.
vals = sorted((d[i]["klein9b"], i) for i in pool)
M = len(vals)
pick = []
for k in range(N):
    seg = vals[k * M // N:(k + 1) * M // N]
    pick.append(seg[len(seg) // 2][1])
assert len(pick) == len(set(pick)) == N
pm = st.mean(d[i]["klein9b"] for i in pick)
om = st.mean(v for v, _ in vals)
tm = st.mean(d[i]["klein9b"] for i in TEST if i in d)
open(f"{R}/ids_main.txt", "w").write("\n".join(pick) + "\n")
open(f"{R}/ids_pilot1.txt", "w").write("\n".join([pick[N // 2], pick[N // 2 + 1]]) + "\n")

CELLS = [
    ("C_V070_I065", 0.70, 0.65, "격자 최고 (arc .140 irse .123, L∞평균 15.0) — 무제약 성능 노선"),
    ("C_V085_I075", 0.85, 0.75, "L∞평균 12.7 — fs12(eps 12) 예산 정합 노선"),
    ("C_V075_I070", 0.75, 0.70, "중간 (arc .107, L∞평균 14.0) — 예산-성능 곡선 중간점"),
    ("C_V065_I065", 0.65, 0.65, "격자 최심 (arc .137 irse .127, L2 2.01) — 육안상 비가시(전체 보기 판정). "
                                "C_V070_I065 와 3장에서 동률이라, 노이즈를 더 쓴 만큼 방어가 느는지 20장으로 가른다"),
]
cfg = {
 "name": "confirm20",
 "purpose": "combo_grid 3장 수치가 비관 쪽으로 치우쳤는지 20장으로 확인한다. "
            "3장(0.427/0.214/0.436)은 모두 모집단 중앙값 아래라 CIDR 천장(=clean ISM) "
            "평균이 0.359 로 눌려 있었다. 모집단은 0.545 다.",
 "question": "후보 4칸의 CIDR 이 분포를 닮은 20쌍에서 얼마인가. 3장 추정과 얼마나 다른가. C_V065_I065 가 C_V070_I065 보다 노이즈를 더 쓴 만큼 방어가 느는가.",
 "script": "/data2/deepfake/DeepFake_Prevention/Prevention/attack_cw_unbounded.py",
 "python": "/home/deepfake/miniforge3/envs/instantid/bin/python",
 "src_dir": f"{E}/src256/celeba",
 "out_root": f"{R}/out",
 "gpus": [0, 1],
 "need_mib": 6000,
 "pairs_csv": None,
 "common": {"eps": 8.0, "eot_k": 4, "eot_min": 0.25, "steps": 800, "bsearch": 40,
            "c_init": 1000, "lr": 0.003, "seed": 7730, "es_patience": 8,
            "es_tol": 0.005, "log_steps": 0, "r50_only": True},
 "cells": [{"tag": t, "tau_vae": tv, "tau_id": ti, "w_vae": 1.0, "w_id": 1.0,
            "intent": {"why": why}} for t, tv, ti, why in CELLS],
 "ids_file": f"{R}/ids_main.txt",
 "pilot": {"cells": ["C_V070_I065"], "ids_file": f"{R}/ids_pilot1.txt", "override": {},
           "why": "가장 깊은 칸 1개 2장. combo_grid 와 하이퍼·시드가 같으므로 viol=0 달성과 "
                  "L2 가 격자 추세(약 1.8)와 어긋나지 않는지 확인한다."},
 "reference": {
   "desc": "combo_grid — 같은 스크립트·하이퍼·시드. 같은 칸이므로 3장 결과와 직접 이어진다",
   "script": f"{E}/runs/combo_grid/config.json",
   "must_match": ["steps", "lr", "c_init", "seed", "bsearch", "es_patience",
                  "es_tol", "eot_k", "eot_min", "eps", "r50_only"],
   "same_ids_file": None},
 "manual": {
   "A1": "combo_grid 와 바뀌는 것은 이미지 집합뿐. 하이퍼는 reference.must_match 11개로 강제한다.",
   "A3": "두 항 모두 켠다(w_vae=w_id=1.0). 이번 실험의 질문은 항의 절제가 아니라 "
         "이미 고른 조합의 CIDR 재측정이므로 끄는 항이 없다.",
   "A4": "파일럿은 가장 깊은 칸 C_V070_I065 2장. 이 칸이 viol=0 을 못 내면 나머지 두 칸은 "
         "더 느슨하므로 볼 필요가 없고, 격자와 하이퍼가 같은데 결과가 다르면 재현성 문제다.",
   "A5": "seed=7730 — combo_grid 와 동일. 같은 칸의 3장↔20장 비교에서 시드 차이를 배제한다.",
   "B1": f"이미지 {N}장 — 튜닝 풀(val/ids50.txt, 50장)에서 klein9b clean ISM 층화추출. "
         f"홀드아웃 val/ids_test150.txt 는 제외한다. CIDR 천장이 곧 clean ISM 이라 "
         f"표본 평균이 어긋나면 기존 baseline(200장) 수치와 비교가 깨진다. "
         f"표본 {pm:.4f} / 튜닝풀 {om:.4f} / 테스트150 {tm:.4f} 로 셋이 정렬된다.",
   "B3": f"{N}장 — 3장은 표본오차가 너무 커서(실제로 모집단 중앙값 아래로 치우쳤다) 칸 사이 "
         f"순위를 못 정한다. 50장 전체는 4칸이면 2 GPU 로 50시간 가까이 걸려 확인 목적에 과하다. "
         f"20장은 튜닝 풀의 40% 이고 층화로 분포를 보존해 약 20시간에 들어온다.",
   "C1": "clean 을 같은 20장으로 다시 재서 분모를 새로 잡는다. 3장 clean(0.358)을 재사용하지 않는다.",
   "C2": "3장 추정과 20장 결과의 차이를 그대로 보고한다. 차이가 크면 3장 격자 순위 전체가 무효다.",
   "C3": "답하는 질문: 후보 4칸의 CIDR 추정값, 3장 추정의 편향 크기, 0.65/0.65 의 추가 이득 유무. "
         "어느 칸이 최종 설정인지(육안 판정 필요)나 200장 메인의 결과는 답하지 않는다.",
   "D1": "스왑은 klein9b. 격자 CIDR 이 klein9b 로 측정됐으므로 같은 모델이라야 3장↔20장이 이어진다.",
   "F1": "결론은 CelebA 튜닝 풀 20쌍·klein9b·이 3칸 한정. 홀드아웃 150장의 예측치가 아니다.",
   "F2": "네 칸은 예산-성능 곡선 위의 점이지 최종 설정 후보 전부가 아니다. 육안 판정 결과에 따라 "
         "더 느슨한 쪽으로 옮길 수 있다.",
 },
}
json.dump(cfg, open(f"{R}/config.json", "w"), ensure_ascii=False, indent=1)
print(f"-> {R}/config.json   이미지 {N}장 / 후보 {len(CELLS)}칸")
print(f"   clean ISM(klein9b)  표본 {pm:.4f} | 튜닝풀50 {om:.4f} | 테스트150 {tm:.4f}")
print(f"   표본 범위 {min(d[i]['klein9b'] for i in pick):.3f} ~ {max(d[i]['klein9b'] for i in pick):.3f}")
