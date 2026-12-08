# -*- coding: utf-8 -*-
"""decoy256_p1 config 생성기 (설정값은 여기 한 곳에만 둔다). 이미 있으면 덮어쓰지 않는다.
fluxvae256_v035i005/make_cfg.py 를 고친 복사본 — 바뀐 것: 이름·경로, 스크립트 attack_cw_decoy.py(= attack_cw_vaesel.py + --decoy_img 만 추가),
칸 4개(디코이 표적 τ 0.30/0.50/0.70 + 무목표 비교 1칸), 모든 칸 VAE 항 끔(w_vae 0)·신원 항 앙상블(r50 + IRSE-101 두 전처리, r50_only 끔)."""
import os, sys, json
E = "/data2/deepfake/exp256"; R = f"{E}/runs/decoy256_p1"
OUT = f"{R}/config.json"
if os.path.exists(OUT): sys.exit(f"{OUT} 이미 있음 — 덮어쓰지 않는다")
fx = json.load(open(f"{E}/runs/fluxvae256_v035i005/config.json"))
remote = dict(fx["remote"], root="/home/deepfake/exp256_assist/decoy256_p1")
DEC = f"{remote['root']}/n000018_0001_01_256.png"          # 원격 경로(러너가 복사). 로컬 원본 decoy/ 폴더
def dcell(tag, t, why):
    return {"tag": tag, "tau_id": -t, "decoy_img": DEC, "w_vae": 0.0, "r50_only": False, "intent": {"vae": "off", "why": why}}
cells = [
    dcell("D030", 0.30, "디코이 표적, 약. 세 인코더 모두에서 디코이와 cos ≥ 0.30."),
    dcell("D050", 0.50, "디코이 표적, 중. cos ≥ 0.50 (IR-SE50 동일인 평균 .58·ArcFace .67 의 아래)."),
    dcell("D070", 0.70, "디코이 표적, 강. cos ≥ 0.70 — 동일인 평균 수준을 넘는다."),
    {"tag": "U005", "tau_id": 0.05, "w_vae": 0.0, "r50_only": False,
     "intent": {"vae": "off", "why": "비교: 같은 앙상블 인코더의 무목표 항(소스와 cos ≤ 0.05). 디코이와 차이 = 목적함수 차이."}},
]
C = dict(fx)
C.update({
 "name": "decoy256_p1",
 "plan": "사용자 지시 1장 파일럿 (11-15) '디코이 방법 1장으로 실험해보자'",
 "purpose": "무목표 신원 항은 인식기 점수만 내리고 육안으로는 같은 사람이었다(memory fr-drop-not-perceived-identity). "
            "임베딩을 실존 다른 인물(디코이) 쪽으로 끌면 신원 인코더로 소스를 읽는 합성기가 디코이 특징을 그리는지 본다.",
 "question": "디코이 표적 항(τ 0.30/0.50/0.70)으로 보호본 합성이 눈에 다른 사람(디코이 쪽)으로 보이는가, 무목표 항(U005)과 다른가, 보호본은 얼마나 비가시인가.",
 "script": "/data2/deepfake/DeepFake_Prevention/Prevention/attack_cw_decoy.py",
 "out_root": f"{R}/out",
 "cells": cells,
 "ids_file": f"{R}/ids_main.txt",
 "pilot": {"cells": ["D050"], "ids_file": f"{R}/ids_pilot.txt", "override": {},
           "why": "새 목적함수라 동등성 기준 없음. 스모크(80스텝, c 1000)에서 세 인코더 모두 디코이 cos 0.56 도달 확인."},
 "remote": remote,
 "decoy": {"local": f"{R}/decoy/n000018_0001_01_256.png", "orig": "/data2/deepfake/face_swap_dataset/source_vgg/n000018_0001_01.png",
           "why": "VGGFace2 정면 중년 남성 — CelebA 검증·테스트셋과 무관, 소스(아시아계 여성)와 성별·인상이 달라 그려지면 눈에 띈다. "
                  "주의: source_vgg 는 VGG 평가 후보 풀이다(그쪽 평가를 하면 이 신원은 빼야 한다)."},
 "swap_models": ["klein9b", "qwen2511"],
})
C["manual"] = dict(fx["manual"])
C["manual"].update({
  "A3": "네 칸 모두 VAE 항 끔(w_vae 0, intent vae=off), 신원 항 w_id 1 앙상블(r50 + IRSE-101 ImageNet·SimSwap 전처리). 디코이 칸은 τ_id = −목표 cos(부호 규약은 스크립트 머리말).",
  "A4": "스모크: D050 상당이 80스텝에 min cos 0.56·viol 0. τ 0.70 도달은 viol 로 보고.",
  "C1": "디코이 세 칸은 목표 cos 만 다르다. U005 와는 목적함수(표적/무목표)만 다르다(같은 인코더·시드·하이퍼).",
  "C3": "답하는 질문: 디코이 표적이 육안 신원 변화를 만드는가(1장, 후보만). 답하지 않는 것: 채택(20장), VAE 경로(꺼 둠).",
  "D1": "스왑 8모델(T5 와 같은 구성): klein9b·qwen2511(DiT, Blackwell) + SimSwap·BlendSwap·UniFace·InstantID·DiffSwap·DiffFace(로컬 1쌍). 추가 지표: cos(디코이, 합성).",
})
json.dump(C, open(OUT, "w"), ensure_ascii=False, indent=1)
print(f"wrote {OUT}: {len(cells)}칸")
