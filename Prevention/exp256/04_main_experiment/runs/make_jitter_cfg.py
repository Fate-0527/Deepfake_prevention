# -*- coding: utf-8 -*-
"""EOT 정렬 지터 파일럿 config 생성 (설정값이 존재하는 유일한 곳 — A1).

왜: 표 3(보호본 소스의 신원 인식)에서 우리 네 τ 칸이 전부 clean 과 같다
    (ArcFace Acc@5/@1 = 1.000/1.000). 공격의 s_id 는 0.63 까지 내려가 있는데도 그렇다.
    원인은 attack_cw_unbounded.py 가 kps/theta 를 루프 '밖'에서 한 번만 뽑아
    그 하나의 정렬 위에서만 최적화하기 때문이다. 평가자는 자기 검출기로
    자기 키포인트를 뽑으므로 그 정렬이 아니다.
무엇: EOT 뷰마다 정렬 키포인트를 흔들어 ID 항을 '정렬에 대한 기댓값'으로 만든다.
사용: make_jitter_cfg.py
"""
import json, os

E = "/data2/deepfake/exp256"
P = "/data2/deepfake/DeepFake_Prevention/Prevention"
R = f"{E}/runs/jitter_pilot"
os.makedirs(R, exist_ok=True)

# combo_grid 와 같은 3장. C_V070_I065 결과가 그대로 있어 J0 대조군의 기준이 된다.
IDS = [l.strip() for l in open(f"{E}/runs/combo_grid/ids_main.txt") if l.strip()]
assert len(IDS) == 3, IDS
open(f"{R}/ids_main.txt", "w").write("\n".join(IDS) + "\n")
open(f"{R}/ids_pilot1.txt", "w").write(IDS[0] + "\n")

# τ 는 0.70/0.65 에 고정한다. 0.65/0.65 는 수익이 역전된 지점이고(표4·qwen2511 CIDR),
# τ_vae 단가가 τ_id 의 6배라 여기서 τ 를 움직이면 지터 효과와 섞인다.
TAU = {"tau_vae": 0.70, "tau_id": 0.65, "w_vae": 1.0, "w_id": 1.0}

# 단계 1 만 돌린다. J2 가 s_eval 을 못 내리면 폭을 키우는 게 아니라 접근을 바꿔야 하므로
# (평가자 kps 이동량이 FaceShield 5.80px vs 우리 0.33px — 검출기 쪽 문제일 수 있다)
# J4·J2SR 을 미리 돌리는 건 낭비다. 한 칸에 3장이면 2 GPU시간이다.
cells = [
 {"tag": "J0", **TAU, "kps_jitter": 0.0, "kps_scale_jitter": 0.0, "kps_rot_jitter": 0.0,
  "intent": {"why": "대조군 겸 코드 무해성 검증. 지터=0 이면 원 스크립트와 같아야 하고 "
                    "combo_grid C_V070_I065 과 수치가 일치해야 한다. 파일럿 1장으로 확인하면 "
                    "나머지 2장은 combo_grid 자산을 그대로 쓴다"}},
 {"tag": "J2", **TAU, "kps_jitter": 2.0, "kps_scale_jitter": 0.0, "kps_rot_jitter": 0.0,
  "intent": {"why": "이전 측정에서 kps 2px 이동만으로 s_id 가 +0.43 올랐다. 그 폭을 EOT 에 넣는다",
             "결과": "효과 없음. s_eval ArcF 0.8004->0.8051, VGGF 0.9410->0.9326, L2 +1.5%. "
                     "원인은 교란 폭이었다 — 측정해 보니 점 지터 2px 은 112 정렬 크롭을 "
                     "2.45px 밖에 못 움직인다. 5점에 독립 노이즈를 주면 최소제곱 유사변환이 "
                     "대부분 상쇄하기 때문이다. FaceShield 가 평가자 kps 를 5.80px 옮기는 것의 절반도 안 된다."}},
 {"tag": "J2SR", **TAU, "kps_jitter": 2.0, "kps_scale_jitter": 0.05, "kps_rot_jitter": 5.0,
  "intent": {"why": "스케일·회전은 전체를 일관되게 비틀어 최소제곱 상쇄를 피한다. 실측 크롭 이동량: "
                    "점2px 2.45 / 점4px 4.71 / 스케일±5% 3.40 / 회전±5도 6.40 / 이 조합 7.70px. "
                    "FaceShield 급(5.80px) 교란을 만드는 유일한 칸이라 J4(4.71px)보다 먼저 본다"}},
]
# J4(점 지터 4px)는 J2SR 결과를 보고 정한다. J2SR 이 되면 '회전·스케일이 핵심' 이라 J4 는 불필요하고,
# J2SR 도 안 되면 정렬 강건성 접근 자체를 접고 검출기 공격으로 넘어간다.
STAGE2 = [
 {"tag": "J4", **TAU, "kps_jitter": 4.0, "kps_scale_jitter": 0.0, "kps_rot_jitter": 0.0,
  "intent": {"why": "J2 가 s_eval 을 내리되 부족할 때만. 과하면 정렬이 깨져 섭동만 는다"}},
 {"tag": "J2SR", **TAU, "kps_jitter": 2.0, "kps_scale_jitter": 0.05, "kps_rot_jitter": 5.0,
  "intent": {"why": "점 지터만으로는 크롭 크기·각도가 안 변한다. J2 가 방향은 맞는데 폭이 "
                    "모자랄 때, 스케일·회전으로 평가자 검출의 실제 변동을 덮는다"}},
]

cfg = {
 "name": "jitter_pilot",
 "purpose": "EOT 에 정렬 지터를 넣어 ID 항의 정렬 과적합을 줄인다. τ 는 고정하고 지터 폭만 흔든다.",
 "question": "정렬 지터가 평가자 기준 소스 신원 유사도(s_eval)를 내리는가. "
             "내린다면 섭동량(L2·PSNR) 대가는 얼마인가.",
 "not_question": "τ 최적값, 스왑 성능(CIDR). 이 파일럿은 소스 쪽 지표만 본다.",
 "script": f"{P}/attack_cw_jitter.py",
 "script_note": "attack_cw_unbounded.py 의 복사본. 메인 실험(main_c065)이 원본을 이미지마다 "
                "새 프로세스로 띄우고 있어 원본을 고치면 실험이 중간부터 바뀐다. 그래서 복사본에만 넣었다. "
                "차이는 jitter_kps() 추가, 인자 3개 추가, 뷰별 (kps,theta) 재계산, s_r50_fix 기록뿐이다.",
 "python": "/home/deepfake/miniforge3/envs/instantid/bin/python",
 "src_dir": f"{E}/src256/celeba",
 "out_root": f"{R}/out",
 "gpus": [0],
 "need_mib": 6000,
 "pairs_csv": None,
 "pairs_canon": f"{E}/csv/clean_celeba.csv",
 "final_eval": False,
 "common": {"eps": 8.0, "eot_k": 4, "eot_min": 0.25, "steps": 800, "bsearch": 40,
            "c_init": 1000, "lr": 0.003, "seed": 7730, "es_patience": 8,
            "es_tol": 0.005, "log_steps": 0, "r50_only": True},
 "cells": cells,
 "stage2_cells": STAGE2,
 "stage2_when": "J2 가 s_eval 을 내렸지만 FaceShield(ArcF 0.725 / VGGF 0.655)에 못 미칠 때만 돌린다. "
                "J2 가 전혀 안 움직이면 폭 문제가 아니므로 J4·J2SR 대신 검출기 공격 항을 검토한다.",
 "ids_file": f"{R}/ids_main.txt",
 "pilot": {"cells": ["J0"], "ids_file": f"{R}/ids_pilot1.txt", "override": {},
           "why": "J0 1장으로 (a) 복사본이 지터=0 에서 원본과 같은 수를 내는지 "
                  "(b) 새 인자 3개가 기록되는지 (c) 라운드당 시간만 본다."},
 "reference": {
   "desc": "combo_grid C_V070_I065 — 같은 3장·같은 하이퍼·같은 시드. J0 는 여기와 일치해야 한다",
   "script": f"{E}/runs/combo_grid/config.json",
   "must_match": ["steps", "lr", "c_init", "seed", "bsearch", "es_patience",
                  "es_tol", "eot_k", "eot_min", "eps", "r50_only"],
   "same_ids_file": f"{E}/runs/combo_grid/ids_main.txt",
   "expect": {"img00000009": {"L2": 2.0992, "s_vae": 0.6999, "s_id": 0.6355},
              "img00000028": {"L2": 1.5051, "s_vae": 0.6977, "s_id": 0.6469},
              "img00000047": {"L2": 1.7221, "s_vae": 0.6985, "s_id": 0.6252}}},
 "eval": {
   "primary": "score_src_eval.py — s_eval = cos(원본 소스, 보호본 소스)를 평가자 검출기로 잰다. "
              "표 3(Acc@k)의 연속값 버전이라 3장에서도 쓸 수 있다.",
   "secondary": "score_quality.py — 섭동량 대가 (PSNR·SSIM·LPIPS·L∞·L2)",
   "visual": "make_confirm_grid.py 계열 네이티브 256 그리드. 육안 판정이 선정 기준이다.",
   "baseline": "J0 와 비교한다. 비교군 대비 평가는 20장 확인 단계에서 한다."},
 "swap_models": [],
 "baselines": [],
 "manual": {
   "A1": "설정값은 이 생성기 한 곳에만 있다. 지터 3개 키는 run_pool.attack_args 가 "
         "--kps_jitter / --kps_scale_jitter / --kps_rot_jitter 로 그대로 넘긴다.",
   "A2": "조기 종료 켬(patience=8). J0 의 라운드 수가 combo_grid 와 같아야 재현이다.",
   "A3": "두 항 모두 켠다(w_vae=w_id=1). 지터는 ID 항의 정렬에만 작용하고 VAE 항은 건드리지 않는다. "
         "VAE 얼굴 마스크 m_face 도 원 kps 로 고정이다 — 마스크는 잠재 위치 선택이라 정렬 민감도가 낮다.",
   "A4": "파일럿은 J0 1장. 재현이 깨지면 코드 변경에 버그가 있는 것이므로 거기서 멈춘다.",
   "A5": "seed=7730. 풀 러너는 --seed 7730+1000k 로 넘긴다(k=목록 내 위치).",
   "B1": "스왑 없음. 이 단계는 보호본 소스만 평가한다.",
   "B2": "3장은 전부 튜닝 풀(combo_grid)이다. 평가셋 200쌍과 겹치지 않는다. "
         "지터 폭 선정은 튜닝이므로 홀드아웃을 쓰면 안 된다.",
   "B3": "3장은 지터 폭 bracketing 용이다. 숫자의 절대값을 주장하지 않는다 — "
         "3장 CIDR 이 20장보다 0.06~0.13 낮게 나오는 편향을 이미 확인했다.",
   "C1": "비교군 보호본은 새로 만들지 않는다. 이 단계의 비교 대상은 J0(지터 끔) 한 칸뿐이고, "
         "같은 스크립트·하이퍼·시드·이미지에서 지터 인자만 다르다. 비교군(FaceShield 등)과의 비교는 "
         "기존 자산으로 이미 재 두었고(results/srceval_c20.csv), 20장 확인 단계에서 같은 표에 올린다.",
   "C2": "제약 미달성(viol>0) 이미지는 버리지 않고 개수를 보고한다.",
   "C3": "답하는 질문: 지터가 s_eval 을 내리는가와 그 대가. τ 재탐색은 다음 단계다.",
   "D1": "지터가 켜지면 s_id 의 의미가 바뀐다 — 고정 정렬 값이 아니라 정렬에 대한 기댓값이다. "
         "그래서 뷰 0(원 정렬)의 값을 s_r50_fix 로 따로 기록해 기존 설정과 직접 비교한다.",
   "E1": "원본 attack_cw_unbounded.py 는 건드리지 않는다. 메인 실험이 쓰는 중이다(md5 e1318f68...).",
   "F1": "결론은 CelebA-HQ 3장·256px·r50 단독 ID 항 한정.",
   "F2": "지터는 ID 항을 '정렬에 대한 기댓값'으로 바꾸므로 같은 τ_id 를 맞추는 비용이 오른다. "
         "L2·PSNR 이 J0 보다 나빠지는 것은 예상된 결과이지 실패가 아니다. 판정은 "
         "'s_eval 이 내려갔는가 / 그 대가가 육안에 보이는가' 두 가지로 하고, 섭동량 비교는 "
         "L∞ 가 아닌 L2·PSNR·SSIM·LPIPS 로 한다(C&W 는 L2 를 최소화하므로 L∞ 가 국소적으로 크다).",
 },
}
json.dump(cfg, open(f"{R}/config.json", "w"), ensure_ascii=False, indent=1)
print(f"-> {R}/config.json")
print(f"   이미지 {IDS}, 칸 {[c['tag'] for c in cells]}, 파일럿 {IDS[0]}")
