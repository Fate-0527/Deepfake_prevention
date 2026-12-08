# -*- coding: utf-8 -*-
"""τ_id 깊은 음수 구간 탐색 config 생성 (설정값이 존재하는 유일한 곳 — A1).

왜: 지금까지 τ_id 는 0.65~0.85 창에서만 움직였다. 그 창에서 수익이 꺾인 것을 보고
    "τ 가 포화됐다" 고 판단했으나 틀렸다 — 항 분리 실험(runs/term_isolation)을 보면
    ID 항 단독으로 τ_id = -0.05 까지 전부 도달하고 비용은 L2 2.043 에 그친다.
    확정 설정(τ0.65/0.65)의 L2 가 2.254 인데 거기서 달성하는 s_id 는 0.638 이다.
    같은 섭동량으로 s_id 를 0.638 -> -0.059 까지 내릴 수 있었는데 목표를 약하게
    잡아 놔서 안 하고 있었다 (힌지는 τ 아래로는 기울기가 0 이다).
    전 범위 단가도 τ_id 가 τ_vae 의 1/6 이다 (0.05당 L2 0.084 vs 0.50).
무엇: τ_vae 를 0.70 에 고정하고 τ_id 만 음수까지 내려 s_eval·섭동량·육안을 본다.
      지터는 쓰지 않는다 — 지터 팔(runs/jitter_pilot)과 섞이면 원인을 못 가린다.
사용: make_taudeep_cfg.py
"""
import json, os

E = "/data2/deepfake/exp256"
P = "/data2/deepfake/DeepFake_Prevention/Prevention"
R = f"{E}/runs/tau_id_deep"
os.makedirs(R, exist_ok=True)

# 지터 팔과 같은 3장. combo_grid C_V070_I065 (τ_id 0.65) 가 얕은 쪽 끝점이 된다.
IDS = [l.strip() for l in open(f"{E}/runs/combo_grid/ids_main.txt") if l.strip()]
assert len(IDS) == 3, IDS
open(f"{R}/ids_main.txt", "w").write("\n".join(IDS) + "\n")
open(f"{R}/ids_pilot1.txt", "w").write(IDS[1] + "\n")   # 18라운드로 제일 가벼운 장

# [2026-11-03 확정] τ_id 0.00~0.65 구간을 메우는 사다리.
# 전수 조사 결과 두 항을 다 켠(w_vae=w_id=1) 실험의 τ_id 는 0.65~0.85 와 오늘 만든 0.30(1장) 뿐이었다.
#   - lr_low 의 음수 칸(-0.15/-0.35/-0.60)은 steps 1600·bsearch 5·lr 0.001~0.0003·조기종료 끔 에
#     이미지도 다른(img00017664, img00000443) 비표준 설정이라 비교군으로 못 쓴다.
#   - term_isolation 의 음수 칸은 VAE 항을 끈(w_vae=0) 실험이다.
# 간격은 0.15 로 잡았다. 실측 실행 간 L2 흔들림이 약 4% 인데 0.05 간격은 약 2.7% 라 묻힌다.
# T030 은 파일럿에 1장 있지만 시드가 다르다(파일럿 idx 0 vs 본 실험 idx 1 -> seed +1000) — 재사용 불가.
cells = [
 {"tag": "T050", "tau_vae": 0.70, "tau_id": 0.50, "w_vae": 1.0, "w_id": 1.0,
  "intent": {"why": "0.65 다음 점. 항 분리에서 ID 단독 τ_id=0.5 는 L2 1.210 에 도달했다"}},
 {"tag": "T035", "tau_vae": 0.70, "tau_id": 0.35, "w_vae": 1.0, "w_id": 1.0,
  "intent": {"why": "빈 구간 0.35~0.60 의 중간"}},
 {"tag": "T030", "tau_vae": 0.70, "tau_id": 0.30, "w_vae": 1.0, "w_id": 1.0,
  "intent": {"why": "파일럿에서 1장 확인된 점(viol=0, s_id 0.281, L2 +18.7%)을 3장으로 채운다"}},
 {"tag": "T015", "tau_vae": 0.70, "tau_id": 0.15, "w_vae": 1.0, "w_id": 1.0,
  "intent": {"why": "빈 구간 0~0.25"}},
 {"tag": "T000", "tau_vae": 0.70, "tau_id": 0.00, "w_vae": 1.0, "w_id": 1.0,
  "intent": {"why": "사다리 끝. 코사인 0 = 원본 신원과 직교. 여기까지 육안에 안 보이면 음수까지 연장한다"}},
]

cfg = {
 "name": "tau_id_deep",
 "purpose": "τ_id 를 음수까지 내려 ID 축에 남은 여유가 실제 방어로 이어지는지 본다.",
 "question": "τ_id 0.65 -> 0.30 -> -0.30 으로 내릴 때 s_eval(평가자 기준 소스 신원)이 내려가는가. "
             "섭동량 대가는 얼마이고 육안에 보이는가.",
 "not_question": "지터 효과(별도 팔), 스왑 성능(CIDR). 이 단계는 소스 쪽 지표만 본다.",
 "script": f"{P}/attack_cw_unbounded.py",
 "script_note": "원본 스크립트 그대로다(지터 없음). 메인 실험도 이 파일을 쓰지만 수정하지 않았으므로 "
                "동시 실행에 문제가 없다(md5 e1318f68291671937ea103549abbe708).",
 "python": "/home/deepfake/miniforge3/envs/instantid/bin/python",
 "src_dir": f"{E}/src256/celeba",
 "out_root": f"{R}/out",
 "gpus": [1],
 "need_mib": 6000,
 "pairs_csv": None,
 "pairs_canon": f"{E}/csv/clean_celeba.csv",
 "final_eval": False,
 "common": {"eps": 8.0, "eot_k": 4, "eot_min": 0.25, "steps": 800, "bsearch": 40,
            "c_init": 1000, "lr": 0.003, "seed": 7730, "es_patience": 8,
            "es_tol": 0.005, "log_steps": 0, "r50_only": True},
 "cells": cells,
 "ids_file": f"{R}/ids_main.txt",
 "pilot": {"cells": ["T030"], "ids_file": f"{R}/ids_pilot1.txt", "override": {},
           "why": "1장으로 τ_id 0.30 이 실제로 달성되는지(viol=0)와 라운드당 시간만 본다. "
                  "항 분리 실험은 ID 항 단독이었으므로 VAE 항을 켠 채로도 되는지는 확인이 필요하다."},
 "reference": {
   "desc": "combo_grid C_V070_I065 — 같은 3장·같은 하이퍼·같은 시드, τ_id 만 0.65. 얕은 쪽 끝점",
   "script": f"{E}/runs/combo_grid/config.json",
   "must_match": ["steps", "lr", "c_init", "seed", "bsearch", "es_patience",
                  "es_tol", "eot_k", "eot_min", "eps", "r50_only"],
   "same_ids_file": f"{E}/runs/combo_grid/ids_main.txt",
   "expect": {"img00000009": {"L2": 2.0992, "s_vae": 0.6999, "s_id": 0.6355},
              "img00000028": {"L2": 1.5051, "s_vae": 0.6977, "s_id": 0.6469},
              "img00000047": {"L2": 1.7221, "s_vae": 0.6985, "s_id": 0.6252}}},
 "eval": {
   "primary": "score_src_eval.py — s_eval. 표 3(Acc@k)의 연속값 버전",
   "secondary": "score_quality.py — 섭동량 대가 (PSNR·SSIM·LPIPS·L∞·L2)",
   "visual": "네이티브 256 그리드. 육안 판정이 선정 기준이다",
   "baseline": "combo_grid C_V070_I065 (τ_id 0.65). 비교군 대비는 20장 확인 단계에서"},
 "swap_models": [],
 "baselines": [],
 "manual": {
   "A1": "설정값은 이 생성기 한 곳에만 있다. τ_vae 는 0.70 고정, τ_id 만 변수다.",
   "A2": "조기 종료 켬(patience=8). τ 가 깊으면 알아서 더 돈다.",
   "A3": "두 항 모두 켠다(w_vae=w_id=1). 항 분리 실험은 한쪽을 껐지만 여기서는 둘 다 켠 "
         "실제 설정에서 τ_id 가 어디까지 가는지를 본다.",
   "A4": "파일럿은 T030 1장. τ_id 0.30 이 VAE 항을 켠 채로도 달성되는지 확인한다.",
   "A5": "seed=7730. 지터 팔과 같은 시드·같은 이미지라 두 팔의 결과를 직접 겹쳐 볼 수 있다.",
   "B1": "스왑 없음.",
   "B2": "3장은 전부 튜닝 풀(combo_grid)이다. 평가셋 200쌍과 겹치지 않는다.",
   "B3": "3장은 bracketing 용이다. 숫자의 절대값을 주장하지 않는다.",
   "C1": "비교 대상은 combo_grid C_V070_I065 하나다. 같은 스크립트·하이퍼·시드·이미지에서 "
         "τ_id 만 다르므로 새로 만들 필요가 없다.",
   "C2": "제약 미달성(viol>0) 이미지는 버리지 않고 개수를 보고한다. "
         "τ_id=-0.30 은 VAE 항과 경합해 달성 못 할 수 있고, 그 자체가 답이다.",
   "C3": "답하는 질문: τ_id 깊이가 s_eval 을 내리는가와 그 대가. 지터 효과는 답하지 않는다.",
   "D1": "스왑 모델 없음 — 이 단계는 보호본 소스만 평가한다. 스왑은 폭이 정해진 뒤 20장 확인 "
         "단계에서 DiT 4종(klein9b, klein4b, qwen2511, qwen2509)으로 돌린다. 기본 추론 설정 불변.",
   "E1": "원본 스크립트를 수정하지 않는다. 메인 실험이 같은 파일을 쓰고 있다.",
   "E2": "GPU1 은 메인 실험 워커와 공유한다(2026-11-03 사용자 결정). 메모리는 3.3GB×2 로 "
         "49GB 중 충분하고 남의 작업은 없다. 속도는 서로 약 1.5~2배 느려진다.",
   "F1": "결론은 CelebA-HQ 3장·256px·r50 단독 ID 항 한정.",
   "F2": "τ_id 를 깊게 가면 L2·PSNR 이 나빠지는 것은 예상된 결과다. 판정은 "
         "'s_eval 이 내려갔는가 / 육안에 보이는가' 로 하고, 섭동량 비교는 L2·PSNR·SSIM·LPIPS 로 한다.",
 },
}
json.dump(cfg, open(f"{R}/config.json", "w"), ensure_ascii=False, indent=1)
print(f"-> {R}/config.json")
print(f"   이미지 {IDS}, 칸 {[c['tag'] for c in cells]}, 파일럿 {IDS[1]}")
